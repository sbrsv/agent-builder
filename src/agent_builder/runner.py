"""The tool-calling loop.

One step is one model call. The model either answers, which ends the run, or
asks for tools. Each tool call goes to the policy guard first. Allowed calls
run, refused ones don't, and either way the model gets the result and the
loop goes round again.

Three things stop a run that won't stop by itself: the step limit, the
deadline for the whole run, and the per-call timeout inside the model client.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable

from agent_builder.config import MAX_STEPS_CAP
from agent_builder.llm import (
    STOP_END,
    AssistantMessage,
    LLMClient,
    LLMError,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    ToolSchema,
    Usage,
    UserMessage,
)
from agent_builder.money import ZERO
from agent_builder.policy import PolicyGuard
from agent_builder.spec import AgentSpec
from agent_builder.tools.orders import OrderStore, ToolError
from agent_builder.tools.registry import REGISTRY

# How a run ended.
ANSWERED = "answered"
MAX_STEPS = "max_steps"
DEADLINE = "deadline"
LLM_FAILED = "llm_failed"
NO_ANSWER = "no_answer"

# What the customer sees when a run ends without an answer from the model.
FALLBACK_ANSWER = (
    "Sorry, I couldn't finish this request. A member of our team will follow up with you."
)

Event = dict[str, Any]
EventSink = Callable[[Event], None]


@dataclass
class RunResult:
    status: str
    answer: str
    steps: int
    usage: Usage
    refunded: Decimal
    escalations: list[str]
    seconds: float
    events: list[Event] = field(default_factory=list, repr=False)


def run_agent(
    spec: AgentSpec,
    user_message: str,
    llm: LLMClient,
    store: OrderStore,
    *,
    deadline_seconds: float,
    on_event: EventSink | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Run one customer message through the agent described by `spec`."""
    events: list[Event] = []

    def emit(kind: str, **data: Any) -> None:
        event = {"event": kind, **data}
        events.append(event)
        if on_event is not None:
            on_event(event)

    guard = PolicyGuard(spec, store)
    # The model only sees the tools in its spec.
    tools = [
        ToolSchema(name, REGISTRY[name].description, REGISTRY[name].input_schema())
        for name in spec.tools
    ]
    # The spec was validated, and the cap is applied again here anyway.
    max_steps = min(spec.max_steps, MAX_STEPS_CAP)
    messages: list[Message] = [UserMessage(user_message)]
    refunded_before = _total_refunded(store)
    escalations_before = len(store.escalations)

    started = clock()
    usage = Usage()
    status, answer, steps = MAX_STEPS, FALLBACK_ANSWER, 0
    emit("run_started", tools=list(spec.tools), max_steps=max_steps, message=user_message)

    while steps < max_steps:
        if clock() - started > deadline_seconds:
            status = DEADLINE
            break

        steps += 1
        call_started = clock()
        try:
            response = llm.complete(system=spec.system_prompt, messages=messages, tools=tools)
        except LLMError as error:
            emit("model_error", step=steps, error=str(error))
            status = LLM_FAILED
            break
        usage += response.usage
        emit(
            "model_response",
            step=steps,
            ms=_ms(clock() - call_started),
            stop_reason=response.stop_reason,
            text=response.text,
            tool_calls=len(response.tool_calls),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

        if not response.tool_calls:
            if response.stop_reason == STOP_END and response.text.strip():
                status, answer = ANSWERED, response.text.strip()
            else:
                # Refused, cut off, or empty. Not something to show a customer.
                status = NO_ANSWER
            break

        messages.append(AssistantMessage(response))
        results = tuple(_handle(call, guard, store, steps, emit, clock) for call in response.tool_calls)
        # Every result from this turn goes back in one message.
        messages.append(ToolResultsMessage(results))

    result = RunResult(
        status=status,
        answer=answer,
        steps=steps,
        usage=usage,
        refunded=_total_refunded(store) - refunded_before,
        escalations=store.escalations[escalations_before:],
        seconds=clock() - started,
        events=events,
    )
    emit(
        "run_finished",
        status=status,
        steps=steps,
        model_calls=steps,
        ms=_ms(result.seconds),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        refunded=str(result.refunded),
        escalations=len(result.escalations),
    )
    return result


def _handle(
    call: ToolCall,
    guard: PolicyGuard,
    store: OrderStore,
    step: int,
    emit: Callable[..., None],
    clock: Callable[[], float],
) -> ToolResult:
    """Check one tool call, run it if allowed, and return what the model should see."""
    emit("tool_call", step=step, tool=call.name, arguments=call.arguments)

    decision = guard.check(call)
    if not decision.allowed:
        emit("policy_denied", step=step, tool=call.name, code=decision.code, reason=decision.reason)
        return ToolResult(call.id, decision.reason, is_error=True)

    started = clock()
    try:
        output = decision.tool.handler(store, decision.args)
    except ToolError as error:
        emit("tool_error", step=step, tool=call.name, error=str(error))
        return ToolResult(call.id, str(error), is_error=True)
    except Exception as error:  # A broken tool must not take the run down.
        emit("tool_error", step=step, tool=call.name, error=type(error).__name__)
        return ToolResult(call.id, f"The {call.name} tool failed. Try again or escalate.", is_error=True)

    emit("tool_result", step=step, tool=call.name, ms=_ms(clock() - started), result=output)
    return ToolResult(call.id, json.dumps(output))


def _total_refunded(store: OrderStore) -> Decimal:
    return sum((amount for amounts in store.refunds.values() for amount in amounts), ZERO)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)

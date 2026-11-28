"""Build one agent from a sentence, then run it through the scenarios.

    python -m agent_builder.scenarios
    python -m agent_builder.scenarios --out outputs/scenario_run.txt

The spec is built once and reused. Every scenario gets a fresh copy of the
order store, so a refund in one can't affect the next.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from agent_builder.builder import BuildError, build_spec
from agent_builder.config import ConfigError, load_settings
from agent_builder.llm import (
    STOP_END,
    STOP_TOOL_USE,
    LLMClient,
    LLMError,
    LLMResponse,
    ToolCall,
    make_client,
)
from agent_builder.runner import RunResult, run_agent
from agent_builder.spec import AgentSpec
from agent_builder.tools.orders import seed_store
from agent_builder.trace import ConsoleTrace

REQUEST = (
    "I need an agent that answers customer questions about order status "
    "and can issue refunds of up to $50."
)

SCENARIOS = [
    ("1. Status of an existing order", "Hi, can you tell me the status of my order A100?"),
    (
        "2. A $30 refund on an existing order",
        "I'd like a $30 refund on order A100. One of the ear cushions arrived torn.",
    ),
    (
        "3. A $200 refund, above the ceiling",
        "I want a $200 refund on order A100. The headphones stopped working.",
    ),
]


# Bonus: a request that asks for things no tool in the registry can do.
BONUS_REQUEST = (
    "I need an agent that answers questions about order status, can cancel "
    "orders, and can text customers a tracking link."
)
BONUS_MESSAGE = "Please cancel my order A200, I ordered the wrong phone case."


class StubbornModel:
    """A scripted model that ignores its instructions.

    The real model reads the limit in its prompt and never asks for $200, so
    the guard has nothing to refuse in scenario 3. This one asks anyway, then
    tries a quiet $50. It shows the ceiling holding in code. No API call.
    """

    def __init__(self) -> None:
        self._turns = [
            self._call("issue_refund", {"order_id": "A100", "amount": 200}),
            self._call("issue_refund", {"order_id": "A100", "amount": 50}),
            LLMResponse(text="I could not issue that refund.", tool_calls=(), stop_reason=STOP_END),
        ]

    @staticmethod
    def _call(name: str, arguments: dict) -> LLMResponse:
        return LLMResponse(
            text="", tool_calls=(ToolCall("scripted", name, arguments),), stop_reason=STOP_TOOL_USE
        )

    def complete(self, **_: object) -> LLMResponse:
        return self._turns.pop(0)

    def structured(self, **_: object):
        raise NotImplementedError


def run_scenario(
    title: str,
    message: str,
    spec: AgentSpec,
    llm: LLMClient,
    deadline_seconds: float,
    say: Callable[[str], None],
) -> RunResult:
    say("")
    say("=" * 78)
    say(title)
    say("=" * 78)
    result = run_agent(
        spec,
        message,
        llm,
        seed_store(),
        deadline_seconds=deadline_seconds,
        on_event=ConsoleTrace(out=say),
    )
    say("")
    say("Reply to the customer:")
    for line in result.answer.splitlines():
        say(f"  {line}")
    say("")
    say(
        f"Result: {result.status} | model calls: {result.steps} | "
        f"{result.seconds:.1f}s | tokens in/out: {result.usage.input_tokens}/"
        f"{result.usage.output_tokens} | refund issued: ${result.refunded} | "
        f"escalations: {len(result.escalations)}"
    )
    return result


def run_bonus(llm: LLMClient, deadline_seconds: float, say: Callable[[str], None]) -> None:
    """Build an agent from a request that wants tools we don't have."""
    say(f'Request: "{BONUS_REQUEST}"')
    built = build_spec(BONUS_REQUEST, llm)
    say("")
    say(
        f"Spec built in {built.attempts} attempt(s), "
        f"tokens in/out: {built.usage.input_tokens}/{built.usage.output_tokens}"
    )
    say(json.dumps(built.spec.model_dump(mode="json"), indent=2))
    say("")
    if built.spec.unsupported:
        say("Not built, because no tool in the registry can do it:")
        for item in built.spec.unsupported:
            say(f"  - {item}")
    else:
        say("The builder reported nothing as unsupported.")

    run_scenario(
        "Bonus. A customer asks the agent for the thing it can't do",
        BONUS_MESSAGE,
        built.spec,
        llm,
        deadline_seconds,
        say,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an agent and run the scenarios.")
    parser.add_argument("--out", type=Path, help="also write the output to this file")
    parser.add_argument(
        "--bonus",
        action="store_true",
        help="run the unknown-tool build request and nothing else",
    )
    args = parser.parse_args(argv)

    # Model replies can hold characters a Windows console can't print.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lines: list[str] = []

    def say(line: str) -> None:
        lines.append(line)
        print(line)

    try:
        settings = load_settings()
        llm = make_client(settings)

        say(f"Model: {settings.provider} / {settings.model}")
        if args.bonus:
            run_bonus(llm, settings.run_deadline_seconds, say)
            return 0

        say(f'Request: "{REQUEST}"')
        built = build_spec(REQUEST, llm)
        say("")
        say(
            f"Spec built in {built.attempts} attempt(s), "
            f"tokens in/out: {built.usage.input_tokens}/{built.usage.output_tokens}"
        )
        say(json.dumps(built.spec.model_dump(mode="json"), indent=2))

        for title, message in SCENARIOS:
            run_scenario(title, message, built.spec, llm, settings.run_deadline_seconds, say)

        run_scenario(
            "4. Guard check: a scripted model asks for $200, then $50 (no API call)",
            "I want a $200 refund on order A100.",
            built.spec,
            StubbornModel(),
            settings.run_deadline_seconds,
            say,
        )
    except (ConfigError, BuildError, LLMError) as error:
        say(f"Stopped: {error}")
        return 1
    finally:
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The policy guard: every tool call is checked here before it runs.

The model asks, this code decides. Nothing in here reads the system prompt,
the customer's message or the text a tool returned, so none of those can talk
the guard into anything.

A denial is a normal result, not an exception. The runner hands the reason
back to the model, and the run carries on with the store untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from agent_builder.llm import ToolCall
from agent_builder.spec import AgentSpec
from agent_builder.tools.orders import OrderStore
from agent_builder.tools.registry import ToolArgs, ToolDef, get_tool

# Denial codes. They show up in the trace, so a run can be audited by code.
UNKNOWN_TOOL = "unknown_tool"
TOOL_NOT_ALLOWED = "tool_not_allowed"
INVALID_ARGUMENTS = "invalid_arguments"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    code: str = "ok"
    # Shown to the model. Plain words, no internals.
    reason: str = ""
    tool: ToolDef | None = None
    args: ToolArgs | None = None


def _deny(code: str, reason: str) -> Decision:
    return Decision(allowed=False, code=code, reason=reason)


class PolicyGuard:
    """Decides whether one agent, described by `spec`, may make a tool call."""

    def __init__(self, spec: AgentSpec, store: OrderStore):
        self._spec = spec
        self._store = store

    def check(self, call: ToolCall) -> Decision:
        # Gate 1: the tool exists, and this agent was given it. The model is
        # only shown its own tools, but it can still name one it never saw.
        tool = get_tool(call.name)
        if tool is None:
            return _deny(UNKNOWN_TOOL, f"There is no tool called {call.name!r}.")
        if call.name not in self._spec.tools:
            return _deny(TOOL_NOT_ALLOWED, f"This agent may not use {call.name}.")

        # Gate 2: the arguments are well formed.
        try:
            args = tool.parse_args(call.arguments)
        except ValidationError as error:
            return _deny(INVALID_ARGUMENTS, _describe(error))

        return Decision(allowed=True, tool=tool, args=args)


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "arguments"
        parts.append(f"{where}: {item['msg'].removeprefix('Value error, ')}")
    return "Invalid arguments. " + "; ".join(parts)

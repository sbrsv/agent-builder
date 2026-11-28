"""The agent spec, and the checks it has to pass before anyone runs it.

A spec is written by a model, so it gets the same treatment as any other
untrusted input. It must match the schema exactly, name only tools that exist
in the registry, and stay under the hard limits in config.py.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from agent_builder.config import HARD_REFUND_CEILING, MAX_STEPS_CAP
from agent_builder.money import to_cents
from agent_builder.tools.registry import get_tool, tool_names

REFUND_TOOL = "issue_refund"

RefundLimit = Annotated[
    Decimal,
    Field(gt=0, le=HARD_REFUND_CEILING, max_digits=10, decimal_places=2),
    AfterValidator(to_cents),
    WithJsonSchema(
        {"type": "number", "description": "Most the agent may refund on one order, in dollars."}
    ),
]


class SpecError(ValueError):
    """The spec is not usable. `problems` lists what is wrong, one line each."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Invalid agent spec: " + "; ".join(problems))


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # Stripped first, so a prompt made of spaces or newlines doesn't count.
    system_prompt: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=20, max_length=4000)
    ]
    tools: list[str] = Field(min_length=1)
    # strict: without it Pydantic reads true as 1 and "6" as 6.
    max_steps: int = Field(strict=True, ge=1, le=MAX_STEPS_CAP)
    refund_limit: RefundLimit | None = None
    # Things the request asked for that no tool in the registry can do. The
    # builder lists them here and must not invent a tool to cover them.
    unsupported: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=200)]
    ] = Field(default_factory=list, max_length=10)

    @field_validator("refund_limit", mode="before")
    @classmethod
    def _limit_is_a_real_number(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("refund_limit must be a number")
        if isinstance(value, float):
            return str(value)
        return value

    @field_validator("tools")
    @classmethod
    def _tools_exist_and_are_unique(cls, names: list[str]) -> list[str]:
        unknown = sorted({name for name in names if get_tool(name) is None})
        if unknown:
            raise ValueError(
                f"unknown tools: {', '.join(unknown)}. "
                f"Available tools: {', '.join(tool_names())}"
            )
        if len(set(names)) != len(names):
            raise ValueError("each tool may be listed only once")
        return names

    @model_validator(mode="after")
    def _refunds_need_a_limit(self) -> AgentSpec:
        # No default here on purpose. A refund agent with no stated limit is a
        # builder mistake, and guessing a number would hide it.
        if REFUND_TOOL in self.tools and self.refund_limit is None:
            raise ValueError(f"refund_limit is required when {REFUND_TOOL} is in tools")
        return self


def validate_spec(raw: str | dict) -> AgentSpec:
    """Turn raw builder output into an AgentSpec, or raise SpecError."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as error:
            raise SpecError([f"not valid JSON: {error.msg}"]) from None

    try:
        return AgentSpec.model_validate(raw)
    except ValidationError as error:
        raise SpecError(_readable(error)) from None


def _readable(error: ValidationError) -> list[str]:
    problems = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "spec"
        message = item["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {message}")
    return problems

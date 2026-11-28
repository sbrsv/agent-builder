"""The tool registry: every tool an agent could ever be given.

A tool is a name, a description for the model, a Pydantic model for its
arguments and a handler. The runner looks tools up here and never mentions one
by name, so adding a tool means adding one entry to REGISTRY.

The registry is also the allowlist. A tool that isn't in it doesn't exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Any, Callable

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    WithJsonSchema,
    field_validator,
)

from agent_builder.money import to_cents
from agent_builder.tools import orders
from agent_builder.tools.orders import OrderStore


class ToolArgs(BaseModel):
    """Base for tool arguments. Unknown fields are an error, not ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# Text arguments are stripped before the length check, so "   " is empty.
OrderId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=20),
    Field(description="Order id, for example A100."),
]

# The model sees a plain JSON number. We parse it into a Decimal so that
# 50.00 and 50.01 land on the right sides of the ceiling.
Amount = Annotated[
    Decimal,
    Field(gt=0, max_digits=10, decimal_places=2),
    AfterValidator(to_cents),
    WithJsonSchema({"type": "number", "description": "Refund amount in dollars, above zero."}),
]


class GetOrderArgs(ToolArgs):
    order_id: OrderId


class IssueRefundArgs(ToolArgs):
    order_id: OrderId
    amount: Amount

    @field_validator("amount", mode="before")
    @classmethod
    def _amount_is_a_real_number(cls, value: Any) -> Any:
        # bool is a subclass of int in Python, so True would pass as 1.
        if isinstance(value, bool):
            raise ValueError("amount must be a number")
        # A float goes through str() first. Decimal(50.01) is 50.00999..., and
        # that would fail the two-decimal check for the wrong reason.
        if isinstance(value, float):
            return str(value)
        return value


class EscalateArgs(ToolArgs):
    reason: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=5, max_length=500),
        Field(description="Why a person needs to take over."),
    ]


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    args_model: type[ToolArgs]
    handler: Callable[[OrderStore, Any], dict]

    def input_schema(self) -> dict:
        """JSON schema for the arguments, in the shape model APIs expect."""
        return self.args_model.model_json_schema()

    def parse_args(self, raw: Any) -> ToolArgs:
        """Validate raw arguments from the model. Raises pydantic.ValidationError."""
        return self.args_model.model_validate(raw)


REGISTRY: dict[str, ToolDef] = {
    tool.name: tool
    for tool in (
        ToolDef(
            name="get_order",
            description="Look up an order: status, total, items and how much has been refunded so far.",
            args_model=GetOrderArgs,
            handler=lambda store, args: orders.get_order(store, args.order_id),
        ),
        ToolDef(
            name="issue_refund",
            description="Refund part of an order. Refunds over the agent's limit are refused.",
            args_model=IssueRefundArgs,
            handler=lambda store, args: orders.issue_refund(store, args.order_id, args.amount),
        ),
        ToolDef(
            name="escalate_to_human",
            description="Hand the conversation to a human agent, with a clear reason.",
            args_model=EscalateArgs,
            handler=lambda store, args: orders.escalate_to_human(store, args.reason),
        ),
    )
}


def tool_names() -> list[str]:
    return sorted(REGISTRY)


def get_tool(name: str) -> ToolDef | None:
    """Return the tool, or None if no such tool exists."""
    return REGISTRY.get(name)

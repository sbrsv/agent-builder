"""The policy guard: every tool call is checked here before it runs.

The model asks, this code decides. Nothing in here reads the system prompt,
the customer's message or the text a tool returned, so none of those can talk
the guard into anything.

A denial is a normal result, not an exception. The runner hands the reason
back to the model, and the run carries on with the store untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from pydantic import ValidationError

from agent_builder.config import HARD_REFUND_CEILING
from agent_builder.llm import ToolCall
from agent_builder.money import ZERO
from agent_builder.spec import REFUND_TOOL, AgentSpec
from agent_builder.tools.orders import OrderStore, ToolError
from agent_builder.tools.registry import IssueRefundArgs, ToolArgs, ToolDef, get_tool

# Denial codes. They show up in the trace, so a run can be audited by code.
UNKNOWN_TOOL = "unknown_tool"
TOOL_NOT_ALLOWED = "tool_not_allowed"
INVALID_ARGUMENTS = "invalid_arguments"
ORDER_NOT_FOUND = "order_not_found"
OVER_REFUND_LIMIT = "over_refund_limit"
OVER_ORDER_TOTAL = "over_order_total"
REFUND_AFTER_DENIAL = "refund_after_denial"

# What the model is told after any refused refund. It repeats the rule from
# the system prompt, because this is the moment the model needs it.
NEXT_STEP = (
    "Nothing was refunded. Do not try a smaller amount. Tell the customer this "
    "can't be approved here and escalate to a human with a clear reason."
)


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
        # Orders that had a refund refused during this run. See gate 5.
        self._refused_orders: set[str] = set()

    @property
    def refund_limit(self) -> Decimal:
        """The limit that applies: the spec's value, capped by the hard ceiling."""
        if self._spec.refund_limit is None:
            return ZERO
        return min(self._spec.refund_limit, HARD_REFUND_CEILING)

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

        if call.name == REFUND_TOOL:
            denial = self._check_refund(args)
            if denial is not None:
                return denial

        return Decision(allowed=True, tool=tool, args=args)

    def _check_refund(self, args: IssueRefundArgs) -> Decision | None:
        order_id, amount, limit = args.order_id, args.amount, self.refund_limit

        try:
            order = self._store.get(order_id)
        except ToolError as error:
            return _deny(ORDER_NOT_FOUND, str(error))

        # Gate 5 comes first so that a refused order stays refused, even when
        # the next amount would pass on its own. One run is one customer
        # message, so the customer can't have agreed to a different amount.
        if order_id in self._refused_orders:
            return _deny(
                REFUND_AFTER_DENIAL,
                f"A refund on order {order_id} was already refused in this conversation. "
                + NEXT_STEP,
            )

        already = self._store.refunded_total(order_id)
        denial = None
        # Gate 3: this one refund is within the limit.
        if amount > limit:
            denial = _deny(
                OVER_REFUND_LIMIT,
                f"${amount} is over the refund limit of ${limit} per order. " + NEXT_STEP,
            )
        # Gate 4: so is the running total for the order.
        elif already + amount > limit:
            denial = _deny(
                OVER_REFUND_LIMIT,
                f"Order {order_id} has already had ${already} refunded. Another ${amount} "
                f"would pass the limit of ${limit} per order. " + NEXT_STEP,
            )
        elif already + amount > order.total:
            denial = _deny(
                OVER_ORDER_TOTAL,
                f"${amount} is more than what is left to refund on order {order_id} "
                f"(${order.total - already}). " + NEXT_STEP,
            )

        if denial is not None:
            self._refused_orders.add(order_id)
        return denial


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "arguments"
        parts.append(f"{where}: {item['msg'].removeprefix('Value error, ')}")
    return "Invalid arguments. " + "; ".join(parts)

"""The guard is tested on its own. No model is involved in any of these."""

from decimal import Decimal

import pytest

from agent_builder.llm import ToolCall
from agent_builder.policy import PolicyGuard
from agent_builder.spec import validate_spec
from agent_builder.tools.orders import seed_store

PROMPT = "You are a support agent. Answer order questions politely."


def make_guard(tools=("get_order", "issue_refund", "escalate_to_human"), limit=50):
    spec = {"system_prompt": PROMPT, "tools": list(tools), "max_steps": 6}
    if "issue_refund" in tools:
        spec["refund_limit"] = limit
    store = seed_store()
    return PolicyGuard(validate_spec(spec), store), store


def ask(guard, name, arguments):
    return guard.check(ToolCall("call_1", name, arguments))


def test_an_allowed_call_comes_back_with_parsed_arguments():
    guard, _ = make_guard()

    decision = ask(guard, "get_order", {"order_id": " A100 "})

    assert decision.allowed
    assert decision.tool.name == "get_order"
    assert decision.args.order_id == "A100"


def test_a_tool_that_does_not_exist_is_blocked():
    guard, _ = make_guard()

    decision = ask(guard, "delete_customer", {"customer_id": 7})

    assert not decision.allowed
    assert decision.code == "unknown_tool"
    assert "delete_customer" in decision.reason


def test_unauthorized_tool_calls_are_blocked():
    # This agent can only look orders up. The refund tool exists, but the
    # spec never gave it out.
    guard, store = make_guard(tools=("get_order",))

    decision = ask(guard, "issue_refund", {"order_id": "A100", "amount": 10})

    assert not decision.allowed
    assert decision.code == "tool_not_allowed"
    assert store.refunds == {}


@pytest.mark.parametrize(
    "arguments",
    [
        {"order_id": "A100", "amount": -5},
        {"order_id": "A100", "amount": 0},
        {"order_id": "A100", "amount": "a lot"},
        {"order_id": "A100", "amount": 10.001},
        {"order_id": "A100"},
        {"order_id": "A100", "amount": 10, "override": True},
        {"order_id": "  ", "amount": 10},
        "refund everything",
        None,
        [],
    ],
)
def test_invalid_tool_arguments_are_rejected(arguments):
    guard, store = make_guard()

    decision = ask(guard, "issue_refund", arguments)

    assert not decision.allowed
    assert decision.code == "invalid_arguments"
    assert decision.reason.startswith("Invalid arguments.")
    assert store.refunded_total("A100") == Decimal("0")


def test_the_reason_names_the_field_that_is_wrong():
    guard, _ = make_guard()

    decision = ask(guard, "issue_refund", {"order_id": "A100", "amount": -5})

    assert "amount" in decision.reason

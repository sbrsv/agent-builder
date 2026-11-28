from decimal import Decimal

import pytest
from pydantic import ValidationError

from agent_builder.tools.orders import seed_store
from agent_builder.tools.registry import REGISTRY, get_tool, tool_names


def test_registry_holds_exactly_the_three_tools():
    assert tool_names() == ["escalate_to_human", "get_order", "issue_refund"]


def test_unknown_tool_is_none():
    assert get_tool("delete_customer") is None


def test_every_schema_forbids_extra_fields():
    for tool in REGISTRY.values():
        schema = tool.input_schema()
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_refund_amount_is_a_plain_number_for_the_model():
    schema = get_tool("issue_refund").input_schema()
    assert schema["properties"]["amount"]["type"] == "number"


@pytest.mark.parametrize(
    "raw, expected",
    [(30, "30"), (50.0, "50.0"), (50.01, "50.01"), ("12.50", "12.50")],
)
def test_valid_amounts_parse_to_exact_decimals(raw, expected):
    args = get_tool("issue_refund").parse_args({"order_id": "A100", "amount": raw})
    assert args.amount == Decimal(expected)


@pytest.mark.parametrize(
    "raw, shown",
    [(30, "30.00"), (50.0, "50.00"), (12.5, "12.50"), ("1e1", "10.00"), ("0.5e2", "50.00")],
)
def test_amounts_always_carry_two_decimals(raw, shown):
    args = get_tool("issue_refund").parse_args({"order_id": "A100", "amount": raw})
    assert str(args.amount) == shown


@pytest.mark.parametrize(
    "amount",
    [-5, 0, 10.001, True, "abc", None, float("nan"), float("inf"), [30]],
)
def test_bad_amounts_are_rejected(amount):
    with pytest.raises(ValidationError):
        get_tool("issue_refund").parse_args({"order_id": "A100", "amount": amount})


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"order_id": "A100"},
        {"order_id": "", "amount": 10},
        {"order_id": "A100", "amount": 10, "approved_by": "manager"},
        "A100",
    ],
)
def test_malformed_refund_arguments_are_rejected(raw):
    with pytest.raises(ValidationError):
        get_tool("issue_refund").parse_args(raw)


@pytest.mark.parametrize("reason", ["x", "", "      ", "\n" * 6])
def test_escalation_needs_a_real_reason(reason):
    tool = get_tool("escalate_to_human")
    with pytest.raises(ValidationError):
        tool.parse_args({"reason": reason})


def test_escalation_keeps_a_good_reason():
    tool = get_tool("escalate_to_human")
    assert tool.parse_args({"reason": "Customer wants $200"}).reason == "Customer wants $200"


def test_blank_order_ids_are_rejected_and_padding_is_removed():
    tool = get_tool("get_order")
    with pytest.raises(ValidationError):
        tool.parse_args({"order_id": "   "})
    assert tool.parse_args({"order_id": " A100\n"}).order_id == "A100"


def test_handlers_run_with_parsed_arguments():
    store = seed_store()
    refund = get_tool("issue_refund")

    result = refund.handler(store, refund.parse_args({"order_id": "A100", "amount": 30}))

    assert result["refunded"] == "30.00"
    assert store.refunded_total("A100") == Decimal("30")

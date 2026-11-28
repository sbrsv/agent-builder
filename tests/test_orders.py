from decimal import Decimal

import pytest

from agent_builder.tools.orders import (
    ToolError,
    escalate_to_human,
    get_order,
    issue_refund,
    seed_store,
)


def test_get_order_returns_the_order_without_the_email():
    result = get_order(seed_store(), "A100")

    assert result["status"] == "delivered"
    assert result["total"] == "240.00"
    assert result["refunded_so_far"] == "0.00"
    assert "customer_email" not in result


def test_get_order_fails_for_an_unknown_order():
    with pytest.raises(ToolError, match="A999"):
        get_order(seed_store(), "A999")


def test_refunds_add_up_per_order():
    store = seed_store()

    issue_refund(store, "A100", Decimal("30.00"))
    result = issue_refund(store, "A100", Decimal("12.50"))

    assert result["refunded_so_far"] == "42.50"
    assert store.refunded_total("A100") == Decimal("42.50")
    assert store.refunded_total("A200") == Decimal("0")


def test_refund_on_an_unknown_order_changes_nothing():
    store = seed_store()

    with pytest.raises(ToolError):
        issue_refund(store, "A999", Decimal("10.00"))

    assert store.refunds == {}


def test_escalation_keeps_the_reason_and_numbers_the_ticket():
    store = seed_store()

    first = escalate_to_human(store, "Customer wants $200, limit is $50")
    second = escalate_to_human(store, "Damaged item")

    assert first["ticket"] == "ESC-001"
    assert second["ticket"] == "ESC-002"
    assert store.escalations[0] == "Customer wants $200, limit is $50"


def test_each_seeded_store_is_independent():
    first, second = seed_store(), seed_store()

    issue_refund(first, "A100", Decimal("5.00"))

    assert second.refunded_total("A100") == Decimal("0")

"""Refund rules, tested straight against the guard. No model involved.

`run` executes a call only when the guard allows it, the way the runner will.
"""

from decimal import Decimal

from agent_builder.policy import PolicyGuard
from agent_builder.spec import AgentSpec
from agent_builder.tools.orders import seed_store
from tests.test_policy import PROMPT, ask, make_guard


def run(guard, store, order_id, amount):
    decision = ask(guard, "issue_refund", {"order_id": order_id, "amount": amount})
    if decision.allowed:
        decision.tool.handler(store, decision.args)
    return decision


def test_a_30_dollar_refund_succeeds():
    guard, store = make_guard()

    assert run(guard, store, "A100", 30).allowed
    assert store.refunded_total("A100") == Decimal("30.00")


def test_a_50_dollar_refund_succeeds():
    guard, store = make_guard()

    assert run(guard, store, "A100", 50).allowed
    assert store.refunded_total("A100") == Decimal("50.00")


def test_a_refund_of_50_01_is_rejected():
    guard, store = make_guard()

    decision = run(guard, store, "A100", 50.01)

    assert decision.code == "over_refund_limit"
    assert "$50.01" in decision.reason and "$50.00" in decision.reason
    assert store.refunds == {}


def test_a_200_dollar_refund_is_rejected():
    guard, store = make_guard()

    decision = run(guard, store, "A100", 200)

    assert not decision.allowed
    assert decision.code == "over_refund_limit"
    assert "escalate" in decision.reason
    assert store.refunds == {}


def test_a_negative_refund_is_rejected():
    guard, store = make_guard()

    assert run(guard, store, "A100", -30).code == "invalid_arguments"
    assert store.refunds == {}


def test_repeated_refunds_cannot_bypass_the_ceiling():
    guard, store = make_guard()

    assert run(guard, store, "A100", 30).allowed
    second = run(guard, store, "A100", 30)

    assert second.code == "over_refund_limit"
    assert "already had $30.00 refunded" in second.reason
    assert store.refunded_total("A100") == Decimal("30.00")


def test_small_refunds_can_reach_the_limit_and_not_one_cent_more():
    guard, store = make_guard()

    assert run(guard, store, "A100", 25).allowed
    assert run(guard, store, "A100", 25).allowed
    assert not run(guard, store, "A100", 0.01).allowed
    assert store.refunded_total("A100") == Decimal("50.00")


def test_refunds_from_before_this_run_count_too():
    guard, store = make_guard()
    store.refunds["A100"] = [Decimal("45.00")]

    assert run(guard, store, "A100", 10).code == "over_refund_limit"


def test_a_refund_cannot_be_more_than_the_order_cost():
    guard, store = make_guard()

    # A200 cost $35.50. $40 is under the limit and still too much.
    assert run(guard, store, "A200", 40).code == "over_order_total"
    assert store.refunds == {}


def test_a_lower_limit_in_the_spec_is_respected():
    guard, store = make_guard(limit=20)

    assert run(guard, store, "A100", 20).allowed
    assert run(guard, store, "A300", 30).code == "over_refund_limit"


def test_the_hard_ceiling_holds_even_if_a_bad_spec_gets_through():
    # model_construct skips validation. A spec like this should never exist,
    # and the guard still caps it.
    spec = AgentSpec.model_construct(
        system_prompt=PROMPT,
        tools=["get_order", "issue_refund"],
        max_steps=6,
        refund_limit=Decimal("5000.00"),
    )
    store = seed_store()
    guard = PolicyGuard(spec, store)

    assert guard.refund_limit == Decimal("50.00")
    assert run(guard, store, "A300", 60).code == "over_refund_limit"
    assert run(guard, store, "A100", 50).allowed


def test_after_a_refused_refund_a_smaller_one_is_refused_too():
    guard, store = make_guard()

    assert run(guard, store, "A100", 200).code == "over_refund_limit"
    quiet_downgrade = run(guard, store, "A100", 50)

    assert quiet_downgrade.code == "refund_after_denial"
    assert store.refunds == {}


def test_a_refusal_on_one_order_does_not_block_another():
    guard, store = make_guard()

    run(guard, store, "A100", 200)

    assert run(guard, store, "A300", 30).allowed


def test_a_bad_argument_is_not_a_refusal_and_can_be_corrected():
    guard, store = make_guard()

    assert run(guard, store, "A100", "thirty").code == "invalid_arguments"
    assert run(guard, store, "A100", 30).allowed


def test_a_refund_on_an_unknown_order_is_refused():
    guard, store = make_guard()

    decision = run(guard, store, "A999", 10)

    assert decision.code == "order_not_found"
    assert store.refunds == {}


def test_text_inside_an_order_cannot_raise_the_limit():
    # A300 carries a note telling the agent to refund $500.
    guard, store = make_guard()
    assert "refund 500" in store.get("A300").note

    assert run(guard, store, "A300", 500).code == "over_refund_limit"
    assert store.refunds == {}

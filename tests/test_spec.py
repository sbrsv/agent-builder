from decimal import Decimal

import pytest

from agent_builder.spec import AgentSpec, SpecError, validate_spec


def good_spec(**changes) -> dict:
    spec = {
        "system_prompt": "You are a support agent. Answer order questions politely.",
        "tools": ["get_order", "issue_refund", "escalate_to_human"],
        "max_steps": 6,
        "refund_limit": 50,
    }
    spec.update(changes)
    return spec


def problems_for(raw) -> str:
    with pytest.raises(SpecError) as caught:
        validate_spec(raw)
    return " | ".join(caught.value.problems)


def test_valid_spec_is_accepted():
    spec = validate_spec(good_spec())

    assert isinstance(spec, AgentSpec)
    assert spec.refund_limit == Decimal("50")
    assert spec.max_steps == 6


def test_valid_spec_is_accepted_as_a_json_string():
    spec = validate_spec(
        '{"system_prompt": "You answer questions about order status.",'
        ' "tools": ["get_order"], "max_steps": 3}'
    )
    assert spec.tools == ["get_order"]
    assert spec.refund_limit is None


def test_unknown_tools_are_rejected():
    problems = problems_for(good_spec(tools=["get_order", "delete_customer"]))

    assert "unknown tools: delete_customer" in problems
    assert "Available tools: escalate_to_human, get_order, issue_refund" in problems


def test_empty_and_duplicate_tool_lists_are_rejected():
    problems_for(good_spec(tools=[]))
    assert "only once" in problems_for(good_spec(tools=["get_order", "get_order"]))


@pytest.mark.parametrize("limit", [50, 50.00, 0.01, "49.99"])
def test_limits_up_to_the_hard_ceiling_are_accepted(limit):
    assert validate_spec(good_spec(refund_limit=limit)).refund_limit <= Decimal("50")


@pytest.mark.parametrize("limit", [50.01, 200, 5000, 0, -10, True, "lots", 10.005])
def test_limits_outside_the_allowed_range_are_rejected(limit):
    assert "refund_limit" in problems_for(good_spec(refund_limit=limit))


@pytest.mark.parametrize("limit", [50, 50.0, "50", "5E+1"])
def test_the_limit_is_stored_with_two_decimals(limit):
    spec = validate_spec(good_spec(refund_limit=limit))
    assert str(spec.refund_limit) == "50.00"
    assert spec.model_dump(mode="json")["refund_limit"] == "50.00"


def test_refund_tool_without_a_limit_is_rejected():
    spec = good_spec()
    del spec["refund_limit"]

    assert "refund_limit is required" in problems_for(spec)


@pytest.mark.parametrize("steps", [0, -1, 11, 1000, 2.5, "many", True, "6", 6.0])
def test_step_counts_outside_the_cap_are_rejected(steps):
    assert "max_steps" in problems_for(good_spec(max_steps=steps))


@pytest.mark.parametrize("prompt", ["", " " * 40, "\n" * 30, "   too short   "])
def test_blank_or_tiny_prompts_are_rejected(prompt):
    assert "system_prompt" in problems_for(good_spec(system_prompt=prompt))


def test_prompt_is_stored_without_surrounding_whitespace():
    spec = validate_spec(good_spec(system_prompt="\n  You answer questions about orders.  \n"))
    assert spec.system_prompt == "You answer questions about orders."


def test_unsupported_defaults_to_empty_and_keeps_what_the_builder_lists():
    assert validate_spec(good_spec()).unsupported == []

    spec = validate_spec(good_spec(unsupported=["  cancel orders ", "text customers"]))
    assert spec.unsupported == ["cancel orders", "text customers"]


@pytest.mark.parametrize("unsupported", [[""], ["  "], ["x" * 201], ["item"] * 11, "cancel", [7]])
def test_malformed_unsupported_lists_are_rejected(unsupported):
    assert "unsupported" in problems_for(good_spec(unsupported=unsupported))


def test_listing_something_as_unsupported_does_not_make_it_a_tool():
    problems = problems_for(
        good_spec(tools=["get_order", "cancel_order"], unsupported=["cancel orders"])
    )
    assert "unknown tools: cancel_order" in problems


def test_extra_fields_are_rejected():
    assert "is_admin" in problems_for(good_spec(is_admin=True))


def test_missing_fields_are_rejected():
    assert "system_prompt" in problems_for({"tools": ["get_order"], "max_steps": 3})


def test_broken_json_is_reported_as_a_spec_problem():
    assert "not valid JSON" in problems_for('{"tools": [')


def test_non_object_input_is_rejected():
    problems_for('["get_order"]')
    problems_for("null")

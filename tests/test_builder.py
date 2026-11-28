from decimal import Decimal

import pytest

from agent_builder.builder import BuildError, build_spec
from agent_builder.llm import LLMError, Usage
from tests.fakes import ScriptedLLM, model_down

REQUEST = (
    "I need an agent that answers customer questions about order status "
    "and can issue refunds of up to $50."
)

GOOD = {
    "system_prompt": "You are a support agent for order status and small refunds.",
    "tools": ["get_order", "issue_refund", "escalate_to_human"],
    "max_steps": 6,
    "refund_limit": 50,
}


def test_a_valid_spec_is_returned_on_the_first_try():
    llm = ScriptedLLM(structured=[GOOD])

    result = build_spec(REQUEST, llm)

    assert result.spec.refund_limit == Decimal("50")
    assert result.attempts == 1
    assert result.usage == Usage(100, 50)


def test_the_model_is_told_which_tools_exist_and_what_the_ceiling_is():
    llm = ScriptedLLM(structured=[GOOD])

    build_spec(REQUEST, llm)

    sent = llm.structured_calls[0]
    for name in ("get_order", "issue_refund", "escalate_to_human"):
        assert name in sent["system"]
    assert "50.00" in sent["system"]
    assert "plain text" in sent["system"]
    assert REQUEST in sent["prompt"]
    assert "refund_limit" in sent["schema"]["properties"]


def test_a_rejected_spec_gets_one_repair_try_with_the_problems_listed():
    bad = {**GOOD, "tools": ["get_order", "send_email"], "refund_limit": 500}
    llm = ScriptedLLM(structured=[bad, GOOD])

    result = build_spec(REQUEST, llm)

    assert result.attempts == 2
    assert result.usage == Usage(200, 100)
    repair = llm.structured_calls[1]["prompt"]
    assert "unknown tools: send_email" in repair
    assert "refund_limit" in repair
    assert REQUEST in repair


BONUS_REQUEST = "An agent that answers order questions and can cancel orders."


def test_a_request_for_a_missing_tool_is_reported_not_invented():
    honest = {
        **GOOD,
        "tools": ["get_order", "escalate_to_human"],
        "refund_limit": None,
        "unsupported": ["cancel orders"],
    }
    llm = ScriptedLLM(structured=[honest])

    result = build_spec(BONUS_REQUEST, llm)

    assert result.attempts == 1
    assert result.spec.tools == ["get_order", "escalate_to_human"]
    assert result.spec.unsupported == ["cancel orders"]
    assert "Never invent a tool name" in llm.structured_calls[0]["system"]


def test_an_invented_tool_is_rejected_and_the_repair_names_the_real_ones():
    invented = {**GOOD, "tools": ["get_order", "cancel_order"], "refund_limit": None}
    repaired = {
        **GOOD,
        "tools": ["get_order", "escalate_to_human"],
        "refund_limit": None,
        "unsupported": ["cancel orders"],
    }
    llm = ScriptedLLM(structured=[invented, repaired])

    result = build_spec(BONUS_REQUEST, llm)

    assert result.attempts == 2
    assert "cancel_order" not in result.spec.tools
    assert result.spec.unsupported == ["cancel orders"]
    repair = llm.structured_calls[1]["prompt"]
    assert "unknown tools: cancel_order" in repair
    assert "Available tools: escalate_to_human, get_order, issue_refund" in repair


def test_a_model_that_keeps_inventing_tools_fails_the_build():
    invented = {**GOOD, "tools": ["get_order", "cancel_order"], "refund_limit": None}
    llm = ScriptedLLM(structured=[invented, invented])

    with pytest.raises(BuildError, match="unknown tools: cancel_order"):
        build_spec(BONUS_REQUEST, llm)


def test_two_bad_specs_fail_the_build_and_nothing_is_returned():
    bad = {**GOOD, "refund_limit": 500}
    llm = ScriptedLLM(structured=[bad, bad])

    with pytest.raises(BuildError) as caught:
        build_spec(REQUEST, llm)

    assert "refund_limit" in " ".join(caught.value.problems)
    assert len(llm.structured_calls) == 2


def test_a_spec_with_refunds_but_no_limit_is_never_given_a_default():
    no_limit = {**GOOD, "refund_limit": None}
    llm = ScriptedLLM(structured=[no_limit, no_limit])

    with pytest.raises(BuildError, match="refund_limit is required"):
        build_spec(REQUEST, llm)


def test_text_that_is_not_json_counts_as_a_bad_spec():
    llm = ScriptedLLM(structured=["Sure! Here is your agent.", GOOD])

    assert build_spec(REQUEST, llm).attempts == 2


@pytest.mark.parametrize("request_text", ["", "   \n ", "x" * 2001])
def test_empty_or_oversized_requests_fail_before_any_model_call(request_text):
    llm = ScriptedLLM()

    with pytest.raises(BuildError):
        build_spec(request_text, llm)

    assert llm.structured_calls == []


def test_a_model_failure_is_not_hidden():
    llm = ScriptedLLM(structured=[model_down()])

    with pytest.raises(LLMError, match="in time"):
        build_spec(REQUEST, llm)

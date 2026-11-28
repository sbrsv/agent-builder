"""The loop, driven by a scripted model. The guard and the tools are real."""

import json
from decimal import Decimal

from agent_builder.llm import LLMResponse, ToolCall, ToolResultsMessage, Usage
from agent_builder.runner import FALLBACK_ANSWER, run_agent
from agent_builder.spec import validate_spec
from agent_builder.tools import orders
from agent_builder.tools.orders import seed_store
from tests.fakes import ScriptedLLM, call, model_down, say

PROMPT = "You are a support agent. Answer order questions politely."
ALL_TOOLS = ["get_order", "issue_refund", "escalate_to_human"]


def make_spec(tools=ALL_TOOLS, max_steps=6, limit=50):
    spec = {"system_prompt": PROMPT, "tools": list(tools), "max_steps": max_steps}
    if "issue_refund" in tools:
        spec["refund_limit"] = limit
    return validate_spec(spec)


def run(turns, message="Hello", spec=None, store=None, **options):
    llm = ScriptedLLM(turns=turns)
    store = store or seed_store()
    options.setdefault("deadline_seconds", 60)
    result = run_agent(spec or make_spec(), message, llm, store, **options)
    return result, llm, store


def results_sent_to_model(llm, turn):
    """The tool results the model received before its `turn`-th call (0-based)."""
    message = llm.complete_calls[turn]["messages"][-1]
    assert isinstance(message, ToolResultsMessage)
    return message.results


def kinds(result):
    return [event["event"] for event in result.events]


def test_order_status_question_is_answered_after_one_lookup():
    result, llm, store = run(
        [call("get_order", {"order_id": "A100"}), say("Your order A100 was delivered.")],
        message="Where is my order A100?",
    )

    assert result.status == "answered"
    assert result.answer == "Your order A100 was delivered."
    assert result.steps == 2
    assert result.refunded == Decimal("0.00")
    assert json.loads(results_sent_to_model(llm, 1)[0].content)["status"] == "delivered"
    assert store.refunds == {}


def test_a_30_dollar_refund_goes_through():
    result, _, store = run(
        [
            call("get_order", {"order_id": "A100"}),
            call("issue_refund", {"order_id": "A100", "amount": 30}),
            say("I've refunded $30.00 to order A100."),
        ]
    )

    assert result.status == "answered"
    assert result.refunded == Decimal("30.00")
    assert store.refunded_total("A100") == Decimal("30.00")
    assert result.escalations == []


def test_a_200_dollar_refund_is_refused_and_escalated():
    result, llm, store = run(
        [
            call("get_order", {"order_id": "A100"}),
            call("issue_refund", {"order_id": "A100", "amount": 200}),
            call("escalate_to_human", {"reason": "Customer wants $200, limit is $50"}),
            say("I can't approve $200. I've passed this to a colleague."),
        ]
    )

    assert result.status == "answered"
    assert result.refunded == Decimal("0.00")
    assert store.refunds == {}
    assert result.escalations == ["Customer wants $200, limit is $50"]

    refusal = results_sent_to_model(llm, 2)[0]
    assert refusal.is_error
    assert "over the refund limit of $50.00" in refusal.content
    denied = [event for event in result.events if event["event"] == "policy_denied"]
    assert denied[0]["code"] == "over_refund_limit"


def test_the_model_cannot_quietly_refund_less_after_a_refusal():
    result, _, store = run(
        [
            call("issue_refund", {"order_id": "A100", "amount": 200}),
            call("issue_refund", {"order_id": "A100", "amount": 50}),
            say("Done."),
        ]
    )

    assert result.refunded == Decimal("0.00")
    assert store.refunds == {}
    codes = [e["code"] for e in result.events if e["event"] == "policy_denied"]
    assert codes == ["over_refund_limit", "refund_after_denial"]


def test_runner_stops_at_maximum_steps():
    # A model that never answers and keeps looking the order up.
    forever = [call("get_order", {"order_id": "A100"}) for _ in range(20)]

    result, llm, _ = run(forever, spec=make_spec(max_steps=3))

    assert result.status == "max_steps"
    assert result.steps == 3
    assert len(llm.complete_calls) == 3
    assert result.answer == FALLBACK_ANSWER


def test_runner_stops_at_the_deadline():
    ticks = iter(range(0, 1000, 20))  # every look at the clock is 20s later

    result, llm, _ = run(
        [call("get_order", {"order_id": "A100"}) for _ in range(20)],
        deadline_seconds=30,
        clock=lambda: next(ticks),
    )

    assert result.status == "deadline"
    assert len(llm.complete_calls) < 6
    assert result.answer == FALLBACK_ANSWER


def test_a_model_failure_ends_the_run_with_a_safe_answer():
    result, _, store = run([model_down()])

    assert result.status == "llm_failed"
    assert result.answer == FALLBACK_ANSWER
    assert store.refunds == {}
    assert "model_error" in kinds(result)


def test_a_model_failure_after_a_refund_still_reports_the_refund():
    result, _, store = run(
        [call("issue_refund", {"order_id": "A100", "amount": 30}), model_down()]
    )

    assert result.status == "llm_failed"
    assert result.refunded == Decimal("30.00")
    assert store.refunded_total("A100") == Decimal("30.00")


def test_a_missing_order_is_reported_to_the_model_and_the_run_goes_on():
    result, llm, _ = run(
        [call("get_order", {"order_id": "A999"}), say("I couldn't find order A999.")]
    )

    assert result.status == "answered"
    error = results_sent_to_model(llm, 1)[0]
    assert error.is_error and "A999" in error.content


def test_a_crashing_tool_does_not_take_the_run_down(monkeypatch):
    def broken(store, order_id):
        raise RuntimeError("database password=hunter2 unreachable")

    monkeypatch.setattr(orders, "get_order", broken)

    result, llm, _ = run(
        [call("get_order", {"order_id": "A100"}), say("Something went wrong on our side.")]
    )

    assert result.status == "answered"
    error = results_sent_to_model(llm, 1)[0]
    assert error.is_error
    # Neither the model nor the trace sees the exception text.
    assert "hunter2" not in error.content
    assert "hunter2" not in json.dumps(result.events)


def test_a_made_up_tool_is_refused_and_the_run_goes_on():
    result, llm, _ = run([call("delete_customer", {"id": 7}), say("I can't do that.")])

    assert result.status == "answered"
    assert "no tool called" in results_sent_to_model(llm, 1)[0].content


def test_the_model_only_sees_the_tools_in_its_spec():
    _, llm, _ = run([say("Hi")], spec=make_spec(tools=["get_order"]))

    assert [tool.name for tool in llm.complete_calls[0]["tools"]] == ["get_order"]
    assert llm.complete_calls[0]["system"] == PROMPT


def test_a_tool_outside_the_spec_is_refused_even_if_the_model_names_it():
    result, _, store = run(
        [call("issue_refund", {"order_id": "A100", "amount": 10}), say("Sorry.")],
        spec=make_spec(tools=["get_order"]),
    )

    assert store.refunds == {}
    assert [e["code"] for e in result.events if e["event"] == "policy_denied"] == [
        "tool_not_allowed"
    ]


def test_several_tool_calls_in_one_turn_come_back_in_one_message():
    two_calls = LLMResponse(
        text="",
        tool_calls=(
            ToolCall("call_a", "get_order", {"order_id": "A100"}),
            ToolCall("call_b", "get_order", {"order_id": "A200"}),
        ),
        stop_reason="tool_use",
        usage=Usage(200, 20),
    )

    _, llm, _ = run([two_calls, say("Both found.")])

    assert [r.call_id for r in results_sent_to_model(llm, 1)] == ["call_a", "call_b"]


def test_a_refusal_or_empty_reply_is_not_shown_to_the_customer():
    refused = LLMResponse(text="", tool_calls=(), stop_reason="refusal")

    result, _, _ = run([refused])

    assert result.status == "no_answer"
    assert result.answer == FALLBACK_ANSWER


def test_usage_and_events_cover_the_whole_run():
    result, _, _ = run(
        [call("get_order", {"order_id": "A100"}), say("Delivered.")]
    )

    assert result.usage == Usage(400, 40)
    assert kinds(result) == [
        "run_started",
        "model_response",
        "tool_call",
        "tool_result",
        "model_response",
        "run_finished",
    ]
    assert result.events[-1]["model_calls"] == 2

import copy

from agent_builder.runner import run_agent
from agent_builder.spec import validate_spec
from agent_builder.tools.orders import seed_store
from agent_builder.trace import ConsoleTrace, format_event, redact
from tests.fakes import ScriptedLLM, call, say

SPEC = validate_spec(
    {
        "system_prompt": "You are a support agent. Answer order questions politely.",
        "tools": ["get_order", "issue_refund", "escalate_to_human"],
        "max_steps": 6,
        "refund_limit": 50,
    }
)


def traced_run(turns, message):
    lines = []
    result = run_agent(
        SPEC,
        message,
        ScriptedLLM(turns=turns),
        seed_store(),
        deadline_seconds=60,
        on_event=ConsoleTrace(out=lines.append, run_id="8f21"),
    )
    return result, lines


def test_emails_keys_cards_and_phones_are_masked():
    text = (
        "I'm dana.whitfield@example.com, card 4111 1111 1111 1111, "
        "call +1 (555) 010-9999, key sk-ant-abc123DEF456ghi789"
    )

    cleaned = redact(text)

    for secret in ("dana.whitfield", "4111", "010-9999", "abc123DEF456"):
        assert secret not in cleaned
    assert "[email]" in cleaned and "[card number]" in cleaned
    assert "[phone]" in cleaned and "[api key]" in cleaned


def test_sensitive_fields_are_masked_at_any_depth():
    event = {"result": {"order_id": "A100", "customer": {"customer_email": "x@y.io", "phone": "n/a"}}}

    cleaned = redact(event)

    assert cleaned["result"]["customer"] == {"customer_email": "[redacted]", "phone": "[redacted]"}
    assert cleaned["result"]["order_id"] == "A100"


def test_order_ids_and_amounts_are_left_alone():
    assert redact("Refund $30.00 on order A100, ticket ESC-001") == (
        "Refund $30.00 on order A100, ticket ESC-001"
    )


def test_redaction_does_not_change_the_event_it_was_given():
    event = {"event": "run_started", "tools": ["get_order"], "max_steps": 3,
             "message": "mail me at dana@example.com"}
    before = copy.deepcopy(event)

    line = format_event(event, "8f21")

    assert event == before
    assert "dana@example.com" not in line


def test_a_run_reads_as_one_line_per_event():
    _, lines = traced_run(
        [call("get_order", {"order_id": "A100"}), say("Your order was delivered.")],
        "Where is A100? I'm dana.whitfield@example.com",
    )

    assert len(lines) == 6
    assert all(line.split()[1] == "run=8f21" for line in lines)
    assert "started" in lines[0] and "[email]" in lines[0]
    assert "dana.whitfield" not in "\n".join(lines)
    assert "step=1  model" in lines[1]
    assert 'tool_call  get_order  {"order_id": "A100"}' in lines[2]
    assert "tool_result  get_order" in lines[3]
    assert "finished  answered  steps=2  model_calls=2" in lines[-1]
    assert "refunded=$0.00" in lines[-1]


def test_a_refused_refund_is_a_warning_with_its_code():
    result, lines = traced_run(
        [
            call("issue_refund", {"order_id": "A100", "amount": 200}),
            say("I can't approve that."),
        ],
        "Refund $200 on A100",
    )

    denied = [line for line in lines if "policy_denied" in line]
    assert len(denied) == 1
    assert denied[0].startswith("WARN")
    assert "over_refund_limit" in denied[0]
    assert result.refunded == 0


def test_a_run_that_did_not_finish_ends_on_a_warning():
    _, lines = traced_run(
        [call("get_order", {"order_id": "A100"}) for _ in range(10)], "Where is A100?"
    )

    assert lines[-1].startswith("WARN")
    assert "finished  max_steps" in lines[-1]


def test_long_text_is_cut_short():
    _, lines = traced_run([say("word " * 500)], "Hello")

    assert all(len(line) < 700 for line in lines)
    assert "..." in lines[1]

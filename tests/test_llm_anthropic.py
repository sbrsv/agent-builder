"""The adapter is tested against a stand-in for the SDK client. No network."""

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from agent_builder.config import Settings
from agent_builder.llm import (
    AssistantMessage,
    LLMError,
    ToolResult,
    ToolResultsMessage,
    ToolSchema,
    Usage,
    UserMessage,
)
from agent_builder.llm_anthropic import AnthropicClient, strict_schema
from agent_builder.spec import AgentSpec
from agent_builder.tools.registry import get_tool

SETTINGS = Settings(
    provider="anthropic",
    model="test-model",
    llm_timeout_seconds=5,
    run_deadline_seconds=10,
    effort="medium",
)


def block(type_, **fields):
    return SimpleNamespace(type=type_, **fields)


def sdk_response(content, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
    )


class FakeSDK:
    """Records what the adapter sends and replies with a canned response."""

    def __init__(self, reply=None, error=None):
        self.sent = None
        self._reply, self._error = reply, error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.sent = params
        if self._error:
            raise self._error
        return self._reply


def client_with(sdk):
    return AnthropicClient(SETTINGS, client=sdk)


def test_tool_calls_and_text_come_back_in_neutral_form():
    content = [
        block("thinking", thinking=""),
        block("text", text="Let me check."),
        block("tool_use", id="call_1", name="get_order", input={"order_id": "A100"}),
    ]
    sdk = FakeSDK(sdk_response(content, stop_reason="tool_use"))

    response = client_with(sdk).complete(
        system="Be helpful.",
        messages=[UserMessage("Where is A100?")],
        tools=[ToolSchema("get_order", "Look up an order", get_tool("get_order").input_schema())],
    )

    assert response.text == "Let me check."
    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].name == "get_order"
    assert response.tool_calls[0].arguments == {"order_id": "A100"}
    assert response.usage == Usage(120, 30)
    assert response.raw is content


def test_request_carries_model_effort_and_strict_tools():
    sdk = FakeSDK(sdk_response([block("text", text="Hi")]))

    client_with(sdk).complete(
        system="Be helpful.",
        messages=[UserMessage("Hello")],
        tools=[ToolSchema("issue_refund", "Refund", get_tool("issue_refund").input_schema())],
    )

    assert sdk.sent["model"] == "test-model"
    assert sdk.sent["system"] == "Be helpful."
    assert sdk.sent["output_config"] == {"effort": "medium"}
    tool = sdk.sent["tools"][0]
    assert tool["strict"] is True
    assert tool["input_schema"]["additionalProperties"] is False
    assert tool["input_schema"]["properties"]["amount"]["type"] == "number"


def test_earlier_turns_are_replayed_unchanged_with_results_in_one_message():
    first_turn = [block("tool_use", id="call_1", name="get_order", input={"order_id": "A100"})]
    sdk = FakeSDK(sdk_response(first_turn, stop_reason="tool_use"))
    client = client_with(sdk)
    first = client.complete(system="s", messages=[UserMessage("hi")], tools=[])

    client.complete(
        system="s",
        messages=[
            UserMessage("hi"),
            AssistantMessage(first),
            ToolResultsMessage((ToolResult("call_1", "not found", is_error=True),)),
        ],
        tools=[],
    )

    wire = sdk.sent["messages"]
    assert wire[0] == {"role": "user", "content": "hi"}
    assert wire[1] == {"role": "assistant", "content": first_turn}
    assert wire[2]["role"] == "user"
    assert wire[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "not found", "is_error": True}
    ]


def test_structured_asks_for_a_json_schema_and_returns_the_text():
    sdk = FakeSDK(sdk_response([block("text", text='{"tools": []}')]))

    text, usage = client_with(sdk).structured(
        system="Build a spec.", prompt="An agent that...", schema=AgentSpec.model_json_schema()
    )

    assert text == '{"tools": []}'
    assert usage == Usage(120, 30)
    fmt = sdk.sent["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert sdk.sent["output_config"]["effort"] == "medium"
    assert set(fmt["schema"]["required"]) == {
        "system_prompt",
        "tools",
        "max_steps",
        "refund_limit",
        "unsupported",
    }


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_structured_fails_when_the_model_does_not_finish(stop_reason):
    sdk = FakeSDK(sdk_response([block("text", text="{")], stop_reason=stop_reason))

    with pytest.raises(LLMError, match=stop_reason):
        client_with(sdk).structured(system="s", prompt="p", schema={"type": "object"})


def test_strict_schema_drops_rules_strict_mode_does_not_accept():
    schema = strict_schema(AgentSpec.model_json_schema())

    assert "minLength" not in schema["properties"]["system_prompt"]
    assert "maximum" not in schema["properties"]["max_steps"]
    assert schema["properties"]["tools"]["items"] == {"type": "string"}
    assert {"type": "null"} in schema["properties"]["refund_limit"]["anyOf"]
    assert schema["additionalProperties"] is False


REQUEST = httpx2.Request("POST", "https://api.example.test/v1/messages")


def status_error(cls, status):
    return cls("boom", response=httpx2.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "error, expected",
    [
        (anthropic.APITimeoutError(request=REQUEST), "in time"),
        (anthropic.APIConnectionError(request=REQUEST), "Could not reach"),
        (status_error(anthropic.AuthenticationError, 401), "API key was rejected"),
        (status_error(anthropic.RateLimitError, 429), "rate limiting"),
        (status_error(anthropic.InternalServerError, 500), "HTTP 500"),
    ],
)
def test_sdk_errors_become_llm_errors_with_safe_messages(error, expected):
    with pytest.raises(LLMError, match=expected):
        client_with(FakeSDK(error=error)).complete(system="s", messages=[], tools=[])


def test_a_missing_key_fails_before_any_call():
    from agent_builder.config import ConfigError

    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicClient(SETTINGS)

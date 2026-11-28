"""Anthropic adapter. The only file that imports the anthropic SDK."""

from __future__ import annotations

from typing import Any

import anthropic

from agent_builder.config import LLM_MAX_RETRIES, MAX_OUTPUT_TOKENS, Settings
from agent_builder.llm import (
    STOP_END,
    STOP_MAX_TOKENS,
    STOP_OTHER,
    STOP_REFUSAL,
    STOP_TOOL_USE,
    AssistantMessage,
    LLMError,
    LLMResponse,
    Message,
    ToolCall,
    ToolResultsMessage,
    ToolSchema,
    Usage,
    UserMessage,
)

_STOP_REASONS = {
    "end_turn": STOP_END,
    "tool_use": STOP_TOOL_USE,
    "max_tokens": STOP_MAX_TOKENS,
    "refusal": STOP_REFUSAL,
}

# Strict tool use and structured output accept a small part of JSON Schema.
# Length and range rules are dropped from what we send. Pydantic still checks
# them when the model's answer comes back, so nothing is lost.
_KEPT_SCHEMA_KEYS = {"type", "description", "enum", "const"}


def strict_schema(schema: dict) -> dict:
    """Reduce a Pydantic JSON schema to the subset strict mode accepts."""
    out: dict[str, Any] = {key: schema[key] for key in _KEPT_SCHEMA_KEYS if key in schema}
    if "anyOf" in schema:
        out["anyOf"] = [strict_schema(option) for option in schema["anyOf"]]
    if "items" in schema:
        out["items"] = strict_schema(schema["items"])
    if "properties" in schema:
        out["properties"] = {
            name: strict_schema(prop) for name, prop in schema["properties"].items()
        }
        # Strict mode wants every property listed. Optional ones stay optional
        # by allowing null.
        out["required"] = list(schema["properties"])
        out["additionalProperties"] = False
    return out


class AnthropicClient:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self._model = settings.model
        self._effort = settings.effort
        self._client = client or anthropic.Anthropic(
            api_key=settings.require_api_key(),
            timeout=settings.llm_timeout_seconds,
            max_retries=LLM_MAX_RETRIES,
        )

    def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSchema]
    ) -> LLMResponse:
        response = self._call(
            system=system,
            messages=[_to_wire(message) for message in messages],
            tools=[
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": strict_schema(tool.input_schema),
                    "strict": True,
                }
                for tool in tools
            ],
            output_config=self._output_config(),
        )
        return _to_response(response)

    def structured(self, *, system: str, prompt: str, schema: dict) -> tuple[str, Usage]:
        response = self._call(
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                **self._output_config(),
                "format": {"type": "json_schema", "schema": strict_schema(schema)},
            },
        )
        parsed = _to_response(response)
        if parsed.stop_reason != STOP_END:
            raise LLMError(f"The model did not finish its answer ({parsed.stop_reason}).")
        return parsed.text, parsed.usage

    def _output_config(self) -> dict:
        return {"effort": self._effort} if self._effort else {}

    def _call(self, *, output_config: dict, **params: Any) -> Any:
        if output_config:
            params["output_config"] = output_config
        try:
            return self._client.messages.create(
                model=self._model, max_tokens=MAX_OUTPUT_TOKENS, **params
            )
        except anthropic.APITimeoutError:
            raise LLMError("The model did not answer in time.") from None
        except anthropic.AuthenticationError:
            raise LLMError("The API key was rejected. Check ANTHROPIC_API_KEY.") from None
        except anthropic.RateLimitError:
            raise LLMError("The model API is rate limiting us.") from None
        except anthropic.APIStatusError as error:
            raise LLMError(f"The model API returned HTTP {error.status_code}.") from None
        except anthropic.APIConnectionError:
            raise LLMError("Could not reach the model API.") from None


def _to_wire(message: Message) -> dict:
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.text}
    if isinstance(message, AssistantMessage):
        return {"role": "assistant", "content": message.response.raw}
    if isinstance(message, ToolResultsMessage):
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": result.call_id,
                    "content": result.content,
                    "is_error": result.is_error,
                }
                for result in message.results
            ],
        }
    raise TypeError(f"Unknown message type: {type(message).__name__}")


def _to_response(response: Any) -> LLMResponse:
    text = "".join(block.text for block in response.content if block.type == "text")
    calls = tuple(
        ToolCall(id=block.id, name=block.name, arguments=block.input)
        for block in response.content
        if block.type == "tool_use"
    )
    return LLMResponse(
        text=text,
        tool_calls=calls,
        stop_reason=_STOP_REASONS.get(response.stop_reason, STOP_OTHER),
        usage=Usage(response.usage.input_tokens, response.usage.output_tokens),
        raw=response.content,
    )

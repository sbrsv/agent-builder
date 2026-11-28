"""What the rest of the code knows about a language model.

The builder and the runner talk to an LLMClient and to the small data classes
in this file. They never import a provider SDK. Supporting another provider
means writing one adapter class and adding it to make_client().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from agent_builder.config import Settings


class LLMError(Exception):
    """A model call failed. The message is safe to log and holds no secrets."""


@dataclass(frozen=True)
class ToolSchema:
    """A tool as the model sees it."""

    name: str
    description: str
    input_schema: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Any  # Whatever the model sent. Not validated yet.


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


# Why the model stopped, in provider-neutral words.
STOP_END = "end"
STOP_TOOL_USE = "tool_use"
STOP_MAX_TOKENS = "max_tokens"
STOP_REFUSAL = "refusal"
STOP_OTHER = "other"


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str
    usage: Usage = Usage()
    # The provider's own form of this turn. It goes back unchanged on the next
    # call, because some models need their earlier output returned exactly.
    raw: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class AssistantMessage:
    response: LLMResponse


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolResultsMessage:
    """Every result from one model turn travels in a single message."""

    results: tuple[ToolResult, ...]


Message = UserMessage | AssistantMessage | ToolResultsMessage


class LLMClient(Protocol):
    def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSchema]
    ) -> LLMResponse:
        """One model turn in a tool-calling conversation."""
        ...

    def structured(self, *, system: str, prompt: str, schema: dict) -> tuple[str, Usage]:
        """Ask for JSON that matches `schema`. Returns the JSON text and the usage."""
        ...


def make_client(settings: Settings) -> LLMClient:
    """Build the client for the configured provider."""
    if settings.provider == "anthropic":
        # Imported here so the SDK is only needed when it is actually used.
        from agent_builder.llm_anthropic import AnthropicClient

        return AnthropicClient(settings)
    raise LLMError(f"No adapter for provider {settings.provider!r}.")

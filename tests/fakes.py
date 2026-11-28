"""A stand-in model that replays a script. No network, same answer every time."""

from __future__ import annotations

import json

from agent_builder.llm import LLMError, LLMResponse, ToolCall, Usage


class ScriptedLLM:
    """Hands out prepared replies in order and remembers what it was asked."""

    def __init__(self, structured=(), turns=()):
        self._structured = list(structured)
        self._turns = list(turns)
        self.structured_calls: list[dict] = []
        self.complete_calls: list[dict] = []

    def structured(self, *, system, prompt, schema):
        self.structured_calls.append({"system": system, "prompt": prompt, "schema": schema})
        reply = self._next(self._structured)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return text, Usage(100, 50)

    def complete(self, *, system, messages, tools):
        self.complete_calls.append(
            {"system": system, "messages": list(messages), "tools": list(tools)}
        )
        return self._next(self._turns)

    @staticmethod
    def _next(queue):
        if not queue:
            raise AssertionError("The script ran out of replies.")
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def say(text: str) -> LLMResponse:
    """A final answer from the model."""
    return LLMResponse(text=text, tool_calls=(), stop_reason="end", usage=Usage(200, 20))


def call(name: str, arguments, call_id: str = "call_1", text: str = "") -> LLMResponse:
    """A model turn that asks for one tool."""
    return LLMResponse(
        text=text,
        tool_calls=(ToolCall(call_id, name, arguments),),
        stop_reason="tool_use",
        usage=Usage(200, 20),
    )


def model_down(message: str = "The model did not answer in time.") -> LLMError:
    return LLMError(message)

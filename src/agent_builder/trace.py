"""Turn runner events into log lines a person can follow.

The runner emits plain dicts. This module prints them, one line per event,
and scrubs personal data and secrets on the way out. Redaction happens here,
at the last moment before text leaves the program, so nothing upstream has to
remember to do it.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable

MAX_TEXT = 300

# Field names whose values are never printed, whatever they hold.
SENSITIVE_KEYS = {"customer_email", "email", "phone", "address", "api_key", "password", "token"}

_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[api key]"),
    # 13 to 19 digits, with optional spaces or dashes: a card number.
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card number]"),
    (re.compile(r"\+?\d[\d ()-]{8,}\d"), "[phone]"),
]

WARN_EVENTS = {"policy_denied", "tool_error", "model_error"}


def redact(value: Any) -> Any:
    """Return a copy of `value` with personal data and secrets masked."""
    if isinstance(value, str):
        for pattern, label in _PATTERNS:
            value = pattern.sub(label, value)
        return value
    if isinstance(value, dict):
        return {
            key: "[redacted]" if str(key).lower() in SENSITIVE_KEYS else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


def _json(value: Any) -> str:
    return _short(json.dumps(value, default=str))


def format_event(event: dict, run_id: str) -> str:
    """One log line for one event. The event itself is left untouched."""
    e = redact(event)
    kind = e["event"]
    level = "WARN" if kind in WARN_EVENTS or e.get("status") not in (None, "answered") else "INFO"
    step = f"step={e['step']}  " if "step" in e else ""
    head = f"{level}  run={run_id}  {step}"

    if kind == "run_started":
        tools = ",".join(e["tools"])
        return f'{head}started  tools={tools}  max_steps={e["max_steps"]}  customer="{_short(e["message"])}"'
    if kind == "model_response":
        said = f'  text="{_short(e["text"])}"' if e["text"] else ""
        return (
            f'{head}model  {e["ms"]}ms  {e["stop_reason"]}  tool_calls={e["tool_calls"]}  '
            f'tokens in={e["input_tokens"]} out={e["output_tokens"]}{said}'
        )
    if kind == "tool_call":
        return f'{head}tool_call  {e["tool"]}  {_json(e["arguments"])}'
    if kind == "tool_result":
        return f'{head}tool_result  {e["tool"]}  {e["ms"]}ms  {_json(e["result"])}'
    if kind == "policy_denied":
        return f'{head}policy_denied  {e["tool"]}  {e["code"]}  "{_short(e["reason"])}"'
    if kind == "tool_error":
        return f'{head}tool_error  {e["tool"]}  "{_short(e["error"])}"'
    if kind == "model_error":
        return f'{head}model_error  "{_short(e["error"])}"'
    if kind == "run_finished":
        return (
            f'{head}finished  {e["status"]}  steps={e["steps"]}  model_calls={e["model_calls"]}  '
            f'{e["ms"]}ms  tokens in={e["input_tokens"]} out={e["output_tokens"]}  '
            f'refunded=${e["refunded"]}  escalations={e["escalations"]}'
        )
    return f"{head}{kind}  {_json({k: v for k, v in e.items() if k != 'event'})}"


class ConsoleTrace:
    """An event sink for the runner. Prints each event as it happens."""

    def __init__(self, out: Callable[[str], None] = print, run_id: str | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:4]
        self._out = out

    def __call__(self, event: dict) -> None:
        self._out(format_event(event, self.run_id))

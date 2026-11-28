"""Settings and hard limits.

Two kinds of values live here. Settings come from the environment, so the
provider, model and timeouts can change without touching code. Hard limits are
constants on purpose: an agent spec is written by a model, and a model must not
be able to raise its own ceiling.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from decimal import Decimal

from dotenv import load_dotenv

# Hard limits. No spec and no environment variable can raise these.
HARD_REFUND_CEILING = Decimal("50.00")
MAX_STEPS_CAP = 10

# Bounds on a single model call. One retry keeps the worst case at twice the
# timeout, and the run deadline sits on top of that.
LLM_MAX_RETRIES = 1
MAX_OUTPUT_TOKENS = 16000

DEFAULT_PROVIDER = "anthropic"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
# Empty is allowed and means the setting is left out of the request.
ALLOWED_EFFORTS = ("", "low", "medium", "high", "xhigh", "max")
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0
DEFAULT_RUN_DEADLINE_SECONDS = 90.0

# Which environment variable holds the key for each provider.
API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
}


class ConfigError(RuntimeError):
    """The environment is missing something, or holds a value we can't use."""


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    llm_timeout_seconds: float
    run_deadline_seconds: float
    # How hard the model thinks. Empty means "don't send it", for models that
    # have no such setting.
    effort: str = DEFAULT_EFFORT
    # repr=False keeps the key out of logs and tracebacks.
    api_key: str | None = field(default=None, repr=False)

    def require_api_key(self) -> str:
        if not self.api_key:
            raise ConfigError(
                f"{API_KEY_ENV[self.provider]} is not set. "
                "Copy .env.example to .env and put your key there."
            )
        return self.api_key


def _positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from None
    if value <= 0:
        raise ConfigError(f"{name} must be above zero, got {raw!r}.")
    return value


def load_settings() -> Settings:
    """Read settings from the environment, and from a local .env if there is one."""
    load_dotenv()

    provider = os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in API_KEY_ENV:
        known = ", ".join(sorted(API_KEY_ENV))
        raise ConfigError(f"LLM_PROVIDER must be one of: {known}. Got {provider!r}.")

    effort = os.environ.get("LLM_EFFORT", DEFAULT_EFFORT).strip().lower()
    if effort not in ALLOWED_EFFORTS:
        allowed = ", ".join(level for level in ALLOWED_EFFORTS if level)
        raise ConfigError(f"LLM_EFFORT must be one of: {allowed}. Got {effort!r}.")

    return Settings(
        provider=provider,
        model=os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip(),
        llm_timeout_seconds=_positive_float(
            "LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS
        ),
        run_deadline_seconds=_positive_float(
            "RUN_DEADLINE_SECONDS", DEFAULT_RUN_DEADLINE_SECONDS
        ),
        effort=effort,
        api_key=os.environ.get(API_KEY_ENV[provider]) or None,
    )

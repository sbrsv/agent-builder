import pytest

from agent_builder import config
from agent_builder.config import ConfigError, load_settings

VARIABLES = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_EFFORT",
    "LLM_TIMEOUT_SECONDS",
    "RUN_DEADLINE_SECONDS",
    "ANTHROPIC_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    # Keep a developer's real .env and shell out of these tests.
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_work_with_an_empty_environment():
    settings = load_settings()

    assert settings.provider == "anthropic"
    assert settings.model == "claude-opus-5-5"
    assert settings.effort == "medium"
    assert settings.llm_timeout_seconds == 30
    assert settings.api_key is None


def test_a_missing_key_gives_a_clear_message():
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY is not set"):
        load_settings().require_api_key()


def test_the_key_never_shows_up_when_settings_are_printed(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-value-123")

    settings = load_settings()

    assert settings.require_api_key() == "secret-value-123"
    assert "secret-value-123" not in repr(settings)
    assert "secret-value-123" not in str(settings)


def test_model_and_effort_can_be_swapped_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_EFFORT", " LOW ")

    settings = load_settings()

    assert settings.model == "claude-sonnet-5-5"
    assert settings.effort == "low"


@pytest.mark.parametrize(
    "name, value",
    [
        ("LLM_PROVIDER", "gemini"),
        ("LLM_EFFORT", "turbo"),
        ("LLM_TIMEOUT_SECONDS", "abc"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("RUN_DEADLINE_SECONDS", "-5"),
    ],
)
def test_bad_values_are_refused_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ConfigError, match=name):
        load_settings()

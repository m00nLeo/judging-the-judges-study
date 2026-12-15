import sys
import types

import pytest

from src.judges.clients import (
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL_ALIASES,
    DryRunJudge,
    OpenRouterJudge,
    build_judge,
)


@pytest.fixture
def fake_openai(monkeypatch):
    """Stands in for the `openai` SDK so these tests neither need it installed
    nor touch the network."""

    class FakeOpenAI:
        def __init__(self, api_key=None, base_url=None, timeout=None):
            self.api_key = api_key
            self.base_url = base_url
            self.timeout = timeout

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", module)
    return module


def test_build_judge_dry_run_returns_dry_run_judge():
    judge = build_judge("gemini-3.8-flash", dry_run=True)
    assert isinstance(judge, DryRunJudge)


def test_build_judge_routes_to_openrouter_when_openrouter_key_set(monkeypatch, fake_openai):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    j_gemini = build_judge("gemini-3.8-flash", dry_run=False)
    assert isinstance(j_gemini, OpenRouterJudge)
    assert j_gemini.name == "gemini-3.8-flash"
    assert j_gemini.model_id == OPENROUTER_MODEL_ALIASES["gemini-3.8-flash"]
    assert str(j_gemini._client.base_url).rstrip("/") == OPENROUTER_BASE_URL

    j_claude = build_judge("claude-sonnet-4-5", dry_run=False)
    assert isinstance(j_claude, OpenRouterJudge)
    assert j_claude.model_id == OPENROUTER_MODEL_ALIASES["claude-sonnet-4-5"]

    j_explicit = build_judge("google/gemini-3.8-flash", dry_run=False)
    assert isinstance(j_explicit, OpenRouterJudge)
    assert j_explicit.model_id == "google/gemini-3.8-flash"


def test_openrouter_judge_raises_clear_error_when_key_missing(monkeypatch, tmp_path):
    import src.judges.clients as clients_mod

    # No fake_openai fixture on purpose and the SDK import is blocked: the key
    # check must fire BEFORE the SDK import, so a missing key is reported as a
    # missing key even on a machine without `openai` installed.
    monkeypatch.setitem(sys.modules, "openai", None)

    monkeypatch.setattr(clients_mod, "DEFAULT_DOTENV_PATH", tmp_path / "nonexistent.env")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        build_judge("gemini-3.8-flash", dry_run=False)


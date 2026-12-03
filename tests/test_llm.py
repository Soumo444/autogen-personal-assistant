"""Provider-layer tests: no network calls, no real keys."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from app import config
from app.services import llm
from app.services.llm import PROVIDERS, create_model_client, provider_summary


class _FakeCandidate:
    """Minimal stand-in for an AutoGen model client."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def create(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls += 1
        if self.fail:
            raise TimeoutError("simulated outage")
        return "answer"

    async def create_stream(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls += 1
        if self.fail:
            raise TimeoutError("simulated outage")
        yield "chunk"

    async def close(self) -> None:
        return None

    def actual_usage(self):
        return llm.RequestUsage(prompt_tokens=1, completion_tokens=1)

    def total_usage(self):
        return self.actual_usage()

    def count_tokens(self, messages, *, tools=()):  # noqa: ANN001
        return 0

    def remaining_tokens(self, messages, *, tools=()):  # noqa: ANN001
        return 100


class _TaggedCandidate(_FakeCandidate):
    """A model that prints its tool call as plain text instead of calling it."""

    async def create(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls += 1
        return SimpleNamespace(content="thinking </think <tool_call>search_web</tool_call>")


# --------------------------------------------------------------------------- #
#  Registry
# --------------------------------------------------------------------------- #
def test_every_provider_has_a_default_model():
    for key, spec in PROVIDERS.items():
        assert spec.default_model, f"{key} has no default model"
        if key != "openai":
            assert spec.base_url, f"{key} needs a base_url"


def test_free_providers_are_marked_free():
    for key in ("gemini", "groq", "openrouter", "ollama"):
        assert PROVIDERS[key].free is True
    assert PROVIDERS["openai"].free is False


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "does-not-exist")
    with pytest.raises(RuntimeError, match="Unknown LLM_PROVIDER"):
        provider_summary()


def test_missing_key_gives_actionable_error(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "")
    with pytest.raises(RuntimeError) as exc:
        create_model_client()
    message = str(exc.value)
    assert "OPENROUTER_API_KEY" in message
    assert "openrouter.ai/keys" in message


# --------------------------------------------------------------------------- #
#  Capabilities
# --------------------------------------------------------------------------- #
def test_openrouter_client_capabilities(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "llm_model", "baidu/ernie-5.5-flash-preview:free")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "sk-or-fake")

    client = create_model_client()
    assert client.model_info["function_calling"] is True
    # Free OpenRouter providers reject json_schema; text-JSON mode is used.
    assert client.model_info["json_output"] is False
    assert client.model_info["structured_output"] is False
    assert client.model_info["vision"] is False


def test_json_mode_disabled_for_non_json_models(monkeypatch):
    """Nemotron doesn't accept structured output either; text mode is used."""
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "llm_model", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "sk-or-fake")

    client = create_model_client()
    assert client.model_info["json_output"] is False


def test_ollama_needs_no_api_key(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "ollama")
    monkeypatch.setattr(config.settings, "llm_model", "qwen2.5:7b")
    client = create_model_client()
    assert client.model_info["function_calling"] is True


def test_free_provider_is_rate_limited(monkeypatch):
    """Free tiers must be paced to avoid mid-run 429s, per provider."""
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "sk-or-fake")
    monkeypatch.setattr(config.settings, "llm_min_interval", -1.0)
    monkeypatch.setattr(config.settings, "llm_failover", False)
    client = create_model_client()
    assert client._min_interval == 3.0  # noqa: SLF001 - explicit pacing contract

    # Groq's free tier allows far more requests per minute, so it is paced
    # tighter; a single global 3.5s floor made every turn needlessly slow.
    monkeypatch.setattr(config.settings, "llm_provider", "groq")
    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-fake")
    monkeypatch.setattr(config.settings, "llm_model", "")
    fast = create_model_client()
    assert fast._min_interval == 1.5  # noqa: SLF001
    assert fast._min_interval < client._min_interval  # noqa: SLF001

    monkeypatch.setattr(config.settings, "llm_provider", "openai")
    monkeypatch.setattr(config.settings, "openai_api_key", "sk-fake")
    paid = create_model_client()
    assert paid._min_interval == 0.0  # noqa: SLF001


# --------------------------------------------------------------------------- #
#  Failover chain
# --------------------------------------------------------------------------- #
def test_free_chain_has_same_provider_alternates(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "llm_model", "baidu/ernie-5.5-flash-preview:free")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "sk-or-fake")
    monkeypatch.setattr(config.settings, "gemini_api_key", "")
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "llm_failover", True)

    summary = provider_summary()
    assert summary["failover"] is True
    assert summary["candidates"][0] == "openrouter:baidu/ernie-5.5-flash-preview:free"
    assert len(summary["candidates"]) > 1
    assert all(c.startswith("openrouter:") for c in summary["candidates"])


def test_chain_adds_configured_free_providers(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "llm_model", "baidu/ernie-5.5-flash-preview:free")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "sk-or-fake")
    monkeypatch.setattr(config.settings, "gemini_api_key", "gm-fake")
    monkeypatch.setattr(config.settings, "groq_api_key", "gq-fake")
    monkeypatch.setattr(config.settings, "llm_failover", True)

    chain = provider_summary()["candidates"]
    assert any(c.startswith("gemini:") for c in chain)
    assert any(c.startswith("groq:") for c in chain)
    # Groq is preferred before Gemini in the chain.
    assert chain.index(next(c for c in chain if c.startswith("groq:"))) < chain.index(
        next(c for c in chain if c.startswith("gemini:"))
    )


def test_failover_switches_to_next_candidate():
    first = _FakeCandidate(fail=True)
    second = _FakeCandidate()
    client = llm.FailoverChatCompletionClient(
        [("first", first), ("second", second)], rounds=1
    )

    assert asyncio.run(client.create([])) == "answer"
    assert first.calls == 1
    assert second.calls == 1
    assert client.last_used == "second"


def test_failover_uses_first_healthy_candidate():
    first = _FakeCandidate()
    second = _FakeCandidate()
    client = llm.FailoverChatCompletionClient(
        [("first", first), ("second", second)], rounds=1
    )

    assert asyncio.run(client.create([])) == "answer"
    assert first.calls == 1
    assert second.calls == 0


def test_failover_reports_when_everything_is_limited():
    client = llm.FailoverChatCompletionClient(
        [("a", _FakeCandidate(fail=True)), ("b", _FakeCandidate(fail=True))],
        rounds=1,
    )
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(client.create([]))
    message = str(exc.value)
    assert "rate limit" in message.lower()
    assert "groq" in message.lower()
    # The chat reply must not expose provider internals or exception names.
    assert "Error code" not in message
    assert "RateLimitError" not in message
    assert "429" not in message
    assert "org_" not in message


def test_failover_skips_a_model_that_prints_its_tool_call():
    bad = _TaggedCandidate()
    good = _FakeCandidate()
    client = llm.FailoverChatCompletionClient([("bad", bad), ("good", good)], rounds=1)

    assert asyncio.run(client.create([])) == "answer"
    assert bad.calls == 1
    assert good.calls == 1
    assert client.last_used == "good"


def test_failover_non_retryable_error_is_raised_immediately():
    class _Fatal(_FakeCandidate):
        async def create(self, *args, **kwargs):  # noqa: ANN002, ANN003
            self.calls += 1
            raise ValueError("bad request that another provider cannot fix")

    fatal = _Fatal()
    second = _FakeCandidate()
    client = llm.FailoverChatCompletionClient(
        [("fatal", fatal), ("second", second)], rounds=1
    )
    with pytest.raises(ValueError):
        asyncio.run(client.create([]))
    assert second.calls == 0


def _rate_limit_error() -> openai.RateLimitError:
    return openai.RateLimitError(
        "429 rate limit",
        response=httpx.Response(429, request=httpx.Request("POST", "https://example.test")),
        body=None,
    )


def test_rate_limited_round_waits_for_the_minute_window():
    client = llm.FailoverChatCompletionClient([("a", _FakeCandidate())], rounds=1, backoff=1)
    assert client._pause_before_retry(0, [_rate_limit_error()]) >= 20.0
    assert client._pause_before_retry(0, [ValueError("a plain failure")]) <= 8.0


def test_geo_blocked_and_broken_tool_models_are_parked_for_hours():
    geo = openai.BadRequestError(
        "bad",
        response=httpx.Response(400, request=httpx.Request("POST", "https://example.test")),
        body={"message": "User location is not supported for the API use."},
    )
    assert llm._cooldown_seconds(geo) == 21600.0
    broken = ValueError("Tool choice is none, but model called a tool (tool_use_failed)")
    assert llm._cooldown_seconds(broken) == 21600.0


def test_all_providers_error_is_user_facing():
    assert issubclass(llm.AllProvidersUnavailable, RuntimeError)
    message = llm._all_failed_message([("groq:x", _rate_limit_error())])
    assert "try again" in message.lower()
    assert "429" not in message


def test_daily_quota_fails_fast_instead_of_retrying_the_chain():
    class _DailyQuota(_FakeCandidate):
        async def create(self, *args, **kwargs):  # noqa: ANN002, ANN003
            self.calls += 1
            raise openai.RateLimitError(
                "quota",
                response=httpx.Response(429, request=httpx.Request("POST", "https://x.test")),
                body={"message": "free-models-per-day limit reached"},
            )

    cand = _DailyQuota()
    client = llm.FailoverChatCompletionClient([("a", cand)], rounds=3, backoff=1)

    with pytest.raises(llm.AllProvidersUnavailable):
        asyncio.run(client.create([]))
    assert cand.calls == 1
    assert client._worth_retrying([]) is False


def test_last_successful_provider_is_tried_first():
    first, second = _FakeCandidate(), _FakeCandidate()
    client = llm.FailoverChatCompletionClient([("a", first), ("b", second)])
    client._last_used = "b"
    assert client._ordered()[0][0] == "b"

    client._cooldown["b"] = time.monotonic() + 60
    assert client._ordered()[0][0] == "a", "a parked provider must not be preferred"


def test_failover_skips_a_model_that_returns_nothing():
    class _Empty(_FakeCandidate):
        async def create(self, *args, **kwargs):  # noqa: ANN002, ANN003
            self.calls += 1
            return SimpleNamespace(content="")

    empty = _Empty()
    good = _FakeCandidate()
    client = llm.FailoverChatCompletionClient([("empty", empty), ("good", good)], rounds=1)

    assert asyncio.run(client.create([])) == "answer"
    assert empty.calls == 1
    assert client.last_used == "good"


def test_empty_reply_detection():
    assert llm._is_empty_reply(SimpleNamespace(content="")) is True
    assert llm._is_empty_reply(SimpleNamespace(content="   ")) is True
    assert llm._is_empty_reply(SimpleNamespace(content=[])) is True
    assert llm._is_empty_reply(SimpleNamespace(content=None)) is True
    assert llm._is_empty_reply(SimpleNamespace(content="hi")) is False
    assert llm._is_empty_reply(SimpleNamespace(content=[object()])) is False


def test_summary_shape(monkeypatch):
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "sk-or-fake")
    summary = provider_summary()
    assert summary["provider"] == "openrouter"
    assert summary["configured"] is True
    assert summary["free"] is True
    assert "gemini" in summary["alternatives"]
    assert isinstance(summary["candidates"], list)


def test_model_override_for_openrouter_is_ignored_by_other_providers(monkeypatch):
    """Switching provider without changing LLM_MODEL must not break."""
    monkeypatch.setattr(config.settings, "llm_provider", "gemini")
    monkeypatch.setattr(config.settings, "llm_model", "baidu/ernie-5.5-flash-preview:free")
    monkeypatch.setattr(config.settings, "gemini_api_key", "gm-fake")

    summary = provider_summary()
    assert summary["model"] == "gemini-flash-lite-latest"


# --------------------------------------------------------------------------- #
#  Provider compatibility + cooldown (regressions found in live runs)
# --------------------------------------------------------------------------- #
def _client(**overrides) -> llm.ThrottledOpenAIChatCompletionClient:
    kwargs = {
        "model": "m",
        "api_key": "k",
        "base_url": "https://example.invalid/v1",
        "model_info": llm.ModelInfo(
            vision=False,
            function_calling=True,
            json_output=False,
            family="unknown",
            structured_output=False,
        ),
        "max_retries": 0,
    }
    kwargs.update(overrides)
    return llm.ThrottledOpenAIChatCompletionClient(**kwargs)


def test_reflection_call_sends_no_tools():
    """Groq 400s on tool_choice='none' with tools; we must strip both."""
    client = _client()
    args, kwargs = client._prepare(
        (["hello"],),
        {"tools": [{"type": "function"}], "tool_choice": "none", "parallel_tool_calls": True},
    )
    assert args[0] == ["hello"]
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs
    assert "parallel_tool_calls" not in kwargs


def test_tool_choice_is_kept_when_tools_are_requested():
    client = _client()
    _, kwargs = client._prepare((["hello"],), {"tools": [{"type": "function"}], "tool_choice": "auto"})
    assert kwargs["tool_choice"] == "auto"
    assert kwargs["tools"] == [{"type": "function"}]


def test_gemini_flattens_foreign_tool_calls():
    """Gemini 3 rejects function calls it did not produce (thought_signature)."""
    from autogen_core.models import (
        AssistantMessage,
        FunctionExecutionResult,
        FunctionExecutionResultMessage,
        UserMessage,
    )

    assistant = AssistantMessage(
        content=[{"id": "c1", "name": "search_emails", "arguments": "{}"}],
        source="GmailAgent",
    )
    tool_msg = FunctionExecutionResultMessage(
        content=[
            FunctionExecutionResult(
                content="25 unread", call_id="c1", is_error=False, name="search_emails"
            )
        ]
    )
    out = llm._flatten_tool_history([UserMessage(content="q", source="user"), assistant, tool_msg])

    assert isinstance(out[1], AssistantMessage)
    assert isinstance(out[1].content, str)
    assert "search_emails" in out[1].content
    assert isinstance(out[2], UserMessage)
    assert "25 unread" in out[2].content


def test_daily_cap_gets_a_long_cooldown():
    class _Daily(Exception):
        body = "Rate limit exceeded: free-models-per-day"

    class _Burst(Exception):
        body = "429 rate limit"

    assert llm._cooldown_seconds(_Daily("boom")) == 21600
    assert llm._cooldown_seconds(_Burst("boom")) == 45


def test_cooldowns_survive_a_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_COOLDOWN_FILE", tmp_path / "cooldowns.json")
    llm._save_cooldowns({"openrouter:x:free": llm.time.monotonic() + 600})

    loaded = llm._load_cooldowns()
    assert "openrouter:x:free" in loaded
    assert loaded["openrouter:x:free"] > llm.time.monotonic()


def test_request_too_large_moves_to_the_next_model():
    """Groq answers 413 when a long tool result exceeds the small model's TPM."""
    response = httpx.Response(413, request=httpx.Request("POST", "https://api.groq.com/v1"))
    exc = openai.APIStatusError("Request too large", response=response, body=None)
    assert llm._is_failover_error(exc) is True


def test_expired_cooldowns_are_dropped(monkeypatch, tmp_path):
    path = tmp_path / "cooldowns.json"
    path.write_text('{"gone": 1}', encoding="utf-8")  # epoch 1 = long past
    monkeypatch.setattr(llm, "_COOLDOWN_FILE", path)
    assert llm._load_cooldowns() == {}


def test_cooled_down_candidate_is_tried_last(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_COOLDOWN_FILE", tmp_path / "cooldowns.json")
    fast = _FakeCandidate()
    capped = _FakeCandidate()
    client = llm.FailoverChatCompletionClient([("capped", capped), ("fast", fast)], rounds=1)
    client._cooldown["capped"] = llm.time.monotonic() + 60

    order = [label for label, _ in client._ordered()]
    assert order == ["fast", "capped"]

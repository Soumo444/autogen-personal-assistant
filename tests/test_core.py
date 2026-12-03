"""Offline tests: no network, no API keys needed.

Run:  python -m pytest -q
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from app.tools.calendar_tools import _parse
from app.tools.weather_tools import describe_code
from app.services import slack_service
from app.config import settings
from app.agents.personal_agents import PersonalAssistantOrchestrator, clean_model_text


def test_unparsed_tool_call_text_is_never_shown():
    from autogen_agentchat.base import TaskResult
    from autogen_agentchat.messages import TextMessage

    result = TaskResult(
        messages=[
            TextMessage(content="reasoning </think <tool_call>search_web</tool_call>", source="assistant")
        ],
        stop_reason="done",
    )
    answer = PersonalAssistantOrchestrator._final_text(result)
    assert "tool_call" not in answer
    assert "did not come back cleanly" in answer


def test_clean_model_text_strips_reasoning_marker():
    assert clean_model_text("</think Fresh answer") == "Fresh answer"
    assert clean_model_text("<|channel|>plain") == "plain"


def test_clean_model_text_strips_autogen_stop_word():
    assert clean_model_text("It is 19 C and dry.\n\nTERMINATE") == "It is 19 C and dry."
    assert clean_model_text("Done.TERMINATE.") == "Done."
    assert clean_model_text("TERMINATE") == ""
    # Ordinary prose that merely ends with the verb must survive untouched.
    assert clean_model_text("Click the button to terminate.") == "Click the button to terminate."


def test_final_text_keeps_a_clean_answer():
    from autogen_agentchat.base import TaskResult
    from autogen_agentchat.messages import TextMessage

    result = TaskResult(
        messages=[TextMessage(content="Spain won. TERMINATE", source="assistant")],
        stop_reason="done",
    )
    assert PersonalAssistantOrchestrator._final_text(result) == "Spain won."


def test_google_env_json_counts_as_configured(tmp_path, monkeypatch):
    """Render has no .secrets/ checkout, only GOOGLE_CLIENT_SECRET_JSON."""
    monkeypatch.setattr(settings, "google_client_secret_file", str(tmp_path / "missing.json"))
    monkeypatch.setattr(settings, "google_web_client_secret_file", str(tmp_path / "missing-web.json"))
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET_JSON", '{"web": {"client_id": "x"}}')
    assert settings.missing_for_google() == []


def test_google_missing_without_file_or_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "google_client_secret_file", str(tmp_path / "missing.json"))
    monkeypatch.setattr(settings, "google_web_client_secret_file", str(tmp_path / "missing-web.json"))
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET_JSON", raising=False)
    assert settings.missing_for_google()


def test_weather_codes():
    assert describe_code(0) == "clear sky"
    assert describe_code(95) == "thunderstorm"
    assert "unknown" in describe_code(1234)


def test_calendar_naive_datetime_gets_timezone():
    parsed = _parse("2026-12-01T09:30:00", datetime.now(timezone.utc))
    assert parsed.tzinfo is not None
    assert parsed.hour == 9


def test_calendar_accepts_z_suffix():
    parsed = _parse("2026-12-01T09:30:00Z", datetime.now(timezone.utc))
    assert parsed.utcoffset() is not None


def test_calendar_invalid_input_falls_back():
    default = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert _parse("not-a-date", default) == default


def test_slack_signature_roundtrip(monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "slack_signing_secret", "s3cret")
    body = b'{"type":"event_callback"}'
    ts = str(int(datetime.now(timezone.utc).timestamp()))

    import hashlib
    import hmac

    base = b"v0:" + ts.encode() + b":" + body
    sig = "v0=" + hmac.new(b"s3cret", base, hashlib.sha256).hexdigest()

    assert slack_service.verify_signature(body, ts, sig) is True
    assert slack_service.verify_signature(body, ts, "v0=deadbeef") is False
    assert slack_service.verify_signature(body, "1", sig) is False  # stale timestamp


def test_split_message_respects_limit():
    text = ("line one\n" * 500).strip()
    chunks = slack_service.split_message(text, limit=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert "\n\n\n" not in "\n".join(chunks)


def test_prompts_require_termination():
    from app.agents import prompts

    for prompt in (prompts.GMAIL_PROMPT, prompts.CALENDAR_PROMPT, prompts.WEATHER_PROMPT, prompts.SEARCH_PROMPT):
        assert "TERMINATE" in prompt

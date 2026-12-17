"""Routing between the one-agent fast path and Magentic-One.

The fast path exists because Magentic-One spends ~5 model calls (plus pacing) on a
single-intent request. These tests pin the rule that keeps multi-step work on the
planner.
"""

from __future__ import annotations

import pytest

from app.agents.personal_agents import (
    PersonalAssistantOrchestrator,
    _direct_profile,
    _extract_facts,
)
from app.config import settings


def test_facts_capture_links_addresses_and_names():
    facts = _extract_facts(
        "I'm Soumojit Sarkar. My GitHub is https://github.com/Soumo444 and "
        "you can also reach me at soumo0155@gmail.com."
    )
    assert "github.com/Soumo444" in facts["github"]
    assert "soumo0155@gmail.com" in facts["emails"]
    assert facts["names"] == ["Soumojit Sarkar"]


def test_facts_survive_later_turns_that_do_not_repeat_them():
    o = PersonalAssistantOrchestrator()
    o._remember("s1", "My GitHub is https://github.com/Soumo444", "Noted.")
    o._remember("s1", "Thanks", "You're welcome.")
    o._remember("s1", "Send the update to priya@example.com", "Sent.")

    context = o._with_history("Now email my AI/ML guidance to the same address", "s1")
    assert "github.com/Soumo444" in context, "an earlier link must not be forgotten"
    assert "priya@example.com" in context
    assert "never ask" in context.lower()


def test_empty_conversation_context_is_left_untouched():
    o = PersonalAssistantOrchestrator()
    assert o._with_history("hello", "fresh") == "hello"


def test_direct_profile_picks_one_domain():
    assert _direct_profile("check my inbox for mails from Rahul") == "email"
    assert _direct_profile("latest email from my sister") == "email"
    assert _direct_profile("what is on my calendar tomorrow") == "calendar"
    assert _direct_profile("weather in Kathmandu today") == "weather"
    assert _direct_profile("details of github.com/Soumo444") == "search"


def test_direct_profile_keeps_everything_when_ambiguous():
    assert _direct_profile("email me the weather forecast") == "all"
    assert _direct_profile("search the web for AI news and email me the summary") == "all"
    assert _direct_profile("hello there") == "all"


def test_mail_plus_calendar_must_keep_gmail_tools():
    # This exact shape used to route to the calendar-only agent, so the model
    # answered "email tools are currently unavailable".
    assert _direct_profile("check my mail and make my reminder in calendar") == "all"
    assert _direct_profile("read my latest mail then book a meeting tomorrow") == "all"


def test_several_emails_stay_on_the_direct_worker(orch):
    task = (
        "Send two short emails now: one to a@example.com saying 'first', "
        "and one to b@example.com saying 'second'. Send both, no questions."
    )
    assert orch._use_fast_path(task) is True


def test_a_genuine_multi_step_request_keeps_the_planner(orch):
    task = "Search the web for AI news, then email me a summary and add a meeting tomorrow."
    assert orch._use_fast_path(task) is False


@pytest.fixture()
def orch(monkeypatch):
    monkeypatch.setattr(settings, "agent_fast_path", True)
    monkeypatch.setattr(settings, "fast_path_max_chars", 400)
    o = PersonalAssistantOrchestrator()
    o._direct = object()  # only "is it built" matters for the routing rule
    return o


@pytest.fixture(autouse=True)
def facts_dir(tmp_path, monkeypatch):
    # Never write conversation facts into the real checkout during tests.
    monkeypatch.setattr(settings, "agent_facts_dir", str(tmp_path / "facts"))


def test_facts_survive_a_process_restart():
    first = PersonalAssistantOrchestrator()
    first._remember("restart-1", "My GitHub is https://github.com/Soumo444", "ok")

    second = PersonalAssistantOrchestrator()  # simulates a free-tier restart
    context = second._with_history("email my project update", "restart-1")
    assert "github.com/Soumo444" in context


@pytest.mark.parametrize(
    "task",
    [
        "What's the weather in Kathmandu tomorrow?",
        "Summarise my 5 latest emails",
        "How many unread emails do I have?",
        "Create a calendar event called Standup tomorrow at 3pm for 30 minutes",
        "Search the web for today's AI news",
        "Book a meeting with the team next Monday at 10",
    ],
)
def test_single_intent_uses_fast_path(orch, task):
    assert orch._use_fast_path(task) is True


@pytest.mark.parametrize(
    "task",
    [
        "Check my calendar then email the team the free slot",
        "Read my latest email and also create a reminder for tomorrow",
        "First summarise the inbox, finally book a meeting",
        "Do both: check the weather and search for flights",
    ],
)
def test_sequential_requests_keep_the_planner(orch, task):
    assert orch._use_fast_path(task) is False


def test_long_requests_keep_the_planner(orch):
    assert orch._use_fast_path("x" * 401) is False


def test_multiple_questions_keep_the_planner(orch):
    assert orch._use_fast_path("What is on my calendar? Any unread mail?") is False


def test_fast_path_can_be_disabled(orch, monkeypatch):
    monkeypatch.setattr(settings, "agent_fast_path", False)
    assert orch._use_fast_path("What's the weather in Paris?") is False


def test_no_direct_agent_means_planner(monkeypatch):
    monkeypatch.setattr(settings, "agent_fast_path", True)
    o = PersonalAssistantOrchestrator()
    assert o._use_fast_path("What's the weather in Paris?") is False

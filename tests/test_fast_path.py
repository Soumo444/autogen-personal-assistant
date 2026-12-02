"""Routing between the one-agent fast path and Magentic-One.

The fast path exists because Magentic-One spends ~5 model calls (plus pacing) on a
single-intent request. These tests pin the rule that keeps multi-step work on the
planner.
"""

from __future__ import annotations

import pytest

from app.agents.personal_agents import PersonalAssistantOrchestrator, _direct_profile
from app.config import settings


def test_direct_profile_picks_one_domain():
    assert _direct_profile("check my inbox for mails from Rahul") == "email"
    assert _direct_profile("latest email from my sister") == "email"
    assert _direct_profile("what is on my calendar tomorrow") == "calendar"
    assert _direct_profile("weather in Kathmandu today") == "weather"
    assert _direct_profile("details of github.com/Soumo444") == "search"


def test_direct_profile_keeps_everything_when_ambiguous():
    assert _direct_profile("email me the weather forecast") == "all"
    assert _direct_profile("hello there") == "all"


@pytest.fixture()
def orch(monkeypatch):
    monkeypatch.setattr(settings, "agent_fast_path", True)
    monkeypatch.setattr(settings, "fast_path_max_chars", 400)
    o = PersonalAssistantOrchestrator()
    o._direct = object()  # only "is it built" matters for the routing rule
    return o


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

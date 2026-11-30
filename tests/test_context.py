"""The agents must know the real date, not guess it from training data."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from app.agents.personal_agents import _now_line
from app.config import settings


def test_now_line_contains_the_real_local_date():
    line = _now_line()
    tz = ZoneInfo(settings.default_timezone or "UTC")
    expected = datetime.now(tz).strftime("%Y-%m-%d")

    assert expected in line
    assert "Today is" in line
    assert "Resolve every relative date" in line


def test_now_line_has_weekday_and_timezone():
    line = _now_line()
    assert any(day in line for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
    assert "UTC" in line

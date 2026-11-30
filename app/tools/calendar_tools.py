"""CalendarTool - real Google Calendar operations over Calendar API v3."""

from __future__ import annotations

import logging
from datetime import date as date_cls, datetime, time as time_cls, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from googleapiclient.errors import HttpError

from app.config import settings
from app.services.google_auth import GoogleNotConnected, get_service, run_google

logger = logging.getLogger(__name__)


def _tz() -> ZoneInfo:
    return ZoneInfo(settings.default_timezone)


async def _calendar_service():
    try:
        return await get_service("calendar", "v3")
    except GoogleNotConnected:
        raise
    except Exception as exc:
        raise GoogleNotConnected(
            f"Google Calendar could not be opened ({type(exc).__name__}: {exc})"
        ) from exc


def _parse(value: str | None, default: datetime) -> datetime:
    """Parse ISO-8601 (with or without offset/'Z'), falling back to `default`."""
    if not value:
        return default
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return default
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_tz())
    return parsed


def _event_start(event: dict[str, Any]) -> str:
    start = event.get("start", {})
    return start.get("dateTime") or start.get("date") or "?"


def _event_end(event: dict[str, Any]) -> str:
    end = event.get("end", {})
    return end.get("dateTime") or end.get("date") or "?"


class CalendarTools:
    """Async Google Calendar tools: list, create, find free slots."""

    async def _fetch_events(self, time_min: datetime, time_max: datetime, max_results: int) -> list[dict]:
        service = await _calendar_service()

        def _list() -> dict:
            return (
                service.events()
                .list(
                    calendarId="primary",
                    timeMin=time_min.isoformat(),
                    timeMax=time_max.isoformat(),
                    maxResults=max(1, min(max_results, 50)),
                    singleEvents=True,
                    orderBy="startTime",
                    timeZone=settings.default_timezone,
                )
                .execute()
            )

        data = await run_google(_list)
        return data.get("items", []) or []

    async def list_events(self, time_min: str = "", time_max: str = "", max_results: int = 10) -> str:
        """List calendar events in a time window (defaults: now -> 7 days).

        Args:
            time_min: ISO-8601 start, e.g. "2026-12-01T00:00:00". Empty = now.
            time_max: ISO-8601 end. Empty = 7 days after time_min.
            max_results: Maximum events to return (1-50).
        """
        now = datetime.now(_tz())
        start = _parse(time_min, now)
        end = _parse(time_max, start + timedelta(days=7))

        try:
            events = await self._fetch_events(start, end, max_results)
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return f"Calendar lookup failed: HTTP {exc.resp.status} {exc.reason}"

        if not events:
            return f"No events between {start.isoformat()} and {end.isoformat()}."

        rows = []
        for event in events:
            attendees = ", ".join(
                a.get("email", "") for a in event.get("attendees", []) or [] if a.get("email")
            )
            rows.append(
                f"- {_event_start(event)} -> {_event_end(event)} | "
                f"{event.get('summary', '(no title)')} | id={event.get('id')}"
                + (f" | attendees: {attendees}" if attendees else "")
            )
        return "\n".join(rows)

    async def create_event(
        self,
        summary: str,
        start_time: str,
        end_time: str,
        description: str = "",
        attendees: str = "",
    ) -> str:
        """Create a calendar event and optionally invite attendees.

        Args:
            summary: Event title.
            start_time: ISO-8601 start, e.g. "2026-12-01T15:00:00".
            end_time: ISO-8601 end, e.g. "2026-12-01T16:00:00".
            description: Optional event description/agenda.
            attendees: Comma-separated email addresses to invite.
        """
        if not summary:
            return "Error: an event summary/title is required."

        now = datetime.now(_tz())
        start = _parse(start_time, now + timedelta(hours=1))
        end = _parse(end_time, start + timedelta(hours=1))
        if end <= start:
            return "Error: end_time must be after start_time."

        body: dict[str, Any] = {
            "summary": summary,
            "description": description or "",
            "start": {"dateTime": start.isoformat(), "timeZone": settings.default_timezone},
            "end": {"dateTime": end.isoformat(), "timeZone": settings.default_timezone},
        }
        emails = [e.strip() for e in (attendees or "").split(",") if e.strip()]
        if emails:
            body["attendees"] = [{"email": e} for e in emails]

        try:
            service = await _calendar_service()
        except GoogleNotConnected as exc:
            return str(exc)

        def _insert() -> dict:
            return service.events().insert(calendarId="primary", body=body).execute()

        try:
            created = await run_google(_insert)
        except HttpError as exc:
            return f"Failed to create event: HTTP {exc.resp.status} {exc.reason}"

        logger.info("Event created: %s", created.get("id"))
        return (
            f"Event created: {summary!r} on {start.isoformat()} -> {end.isoformat()} "
            f"(id={created.get('id')}, link={created.get('htmlLink', 'n/a')})"
        )

    async def find_free_slots(
        self,
        date: str,
        duration_minutes: int = 60,
        work_start_hour: int = 9,
        work_end_hour: int = 18,
    ) -> str:
        """Find free gaps in the calendar for a given day.

        Args:
            date: Day to inspect, "YYYY-MM-DD".
            duration_minutes: Minimum meeting length in minutes.
            work_start_hour: Start of the search window (24h clock).
            work_end_hour: End of the search window (24h clock).
        """
        try:
            day = date_cls.fromisoformat(date.strip())
        except ValueError:
            return "Error: date must be in YYYY-MM-DD format."

        tz = _tz()
        window_start = datetime.combine(day, time_cls(hour=max(0, min(work_start_hour, 23))), tz)
        window_end = datetime.combine(day, time_cls(hour=max(1, min(work_end_hour, 24))), tz)
        # datetime can't take hour=24
        if work_end_hour >= 24:
            window_end = datetime.combine(day, time_cls(23, 59, 59), tz)

        try:
            events = await self._fetch_events(window_start, window_end, 50)
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return f"Calendar lookup failed: HTTP {exc.resp.status} {exc.reason}"

        busy: list[tuple[datetime, datetime]] = []
        for event in events:
            if "dateTime" not in event.get("start", {}):
                continue  # skip all-day events
            start = _parse(event["start"].get("dateTime"), window_start)
            end = _parse(event["end"].get("dateTime"), window_end)
            busy.append((max(start, window_start), min(end, window_end)))
        busy.sort()

        free: list[tuple[datetime, datetime]] = []
        cursor = window_start
        for start, end in busy:
            if start > cursor and start - cursor >= timedelta(minutes=duration_minutes):
                free.append((cursor, start))
            cursor = max(cursor, end)
        if window_end - cursor >= timedelta(minutes=duration_minutes):
            free.append((cursor, window_end))

        if not free:
            return f"No free slot of {duration_minutes} minutes on {day.isoformat()}."

        return "Free slots on {}:\n".format(day.isoformat()) + "\n".join(
            f"- {s.strftime('%H:%M')} - {e.strftime('%H:%M')}" for s, e in free
        )


calendar_tools = CalendarTools()

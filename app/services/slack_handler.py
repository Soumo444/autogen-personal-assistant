"""Shared Slack event handling for BOTH transports:

- HTTP Events API  -> FastAPI background task
- Socket Mode      -> persistent websocket (no public URL, no ngrok)
"""

from __future__ import annotations

import logging
import re

from app.agents.personal_agents import orchestrator
from app.config import settings
from app.services import slack_service

logger = logging.getLogger(__name__)

_MENTION_RE = re.compile(r"<@[A-Z0-9]+>")


def is_actionable_event(event: dict) -> bool:
    """True for human messages the bot should answer."""
    if event.get("bot_id") or event.get("subtype"):
        return False
    if not (event.get("text") or "").strip():
        return False

    event_type = event.get("type")
    if event_type == "app_mention":
        return True
    if event_type == "message" and event.get("channel_type") == "im":
        return True
    return False


async def handle_slack_event(event: dict) -> None:
    """Post a placeholder, run the agents, then replace it with the answer."""
    channel = event.get("channel", "")
    thread_ts = event.get("thread_ts") or event.get("ts")
    session_id = f"slack:{channel}"

    if settings.allowed_channels and channel not in settings.allowed_channels:
        logger.warning("Ignoring Slack event from non-allowed channel %s", channel)
        return

    text = _MENTION_RE.sub("", event.get("text", "")).strip()
    if not text:
        return

    placeholder_ts: str | None = None
    try:
        placeholder_ts = await slack_service.post_message(
            channel, ":hourglass_flowing_sand: Working on it…", thread_ts
        )
    except Exception:
        logger.exception("Could not post Slack placeholder")

    try:
        reply = await orchestrator.run(text, session_id=session_id)
    except Exception as exc:  # never lose the user's thread
        logger.exception("Slack task failed")
        reply = f"Something went wrong while running that request: {exc}"

    try:
        if placeholder_ts:
            await slack_service.update_message(channel, placeholder_ts, reply)
        else:
            await slack_service.post_message(channel, reply, thread_ts)
    except Exception:
        logger.exception("Could not send Slack reply")

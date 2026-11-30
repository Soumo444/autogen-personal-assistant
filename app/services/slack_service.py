"""Slack integration: request-signature verification + messaging helpers."""

from __future__ import annotations

import hashlib
import hmac
import logging
import time

from slack_sdk.web.async_client import AsyncWebClient

from app.config import settings

logger = logging.getLogger(__name__)

MAX_REQUEST_SKEW_SECONDS = 60 * 5

_client: AsyncWebClient | None = None


def verify_signature(body: bytes, timestamp: str, signature: str) -> bool:
    """Verify Slack's v0 request signature (and reject replays)."""
    if not settings.slack_signing_secret or not timestamp or not signature:
        return False
    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return False
    if abs(time.time() - ts) > MAX_REQUEST_SKEW_SECONDS:
        return False

    base = b"v0:" + str(timestamp).encode("utf-8") + b":" + body
    expected = "v0=" + hmac.new(
        settings.slack_signing_secret.encode("utf-8"), base, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def get_client() -> AsyncWebClient:
    global _client
    if _client is None:
        if not settings.slack_bot_token:
            raise RuntimeError("SLACK_BOT_TOKEN is not set")
        _client = AsyncWebClient(token=settings.slack_bot_token)
    return _client


def split_message(text: str, limit: int | None = None) -> list[str]:
    """Split long agent answers into Slack-sized chunks on line boundaries."""
    limit = limit or settings.slack_max_chars
    text = (text or "").strip() or "(empty response)"
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = window.rfind("\n")
        if cut < limit // 2:  # no useful newline, hard-cut on a space
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


async def post_message(channel: str, text: str, thread_ts: str | None = None) -> str | None:
    """Post a message (threaded if thread_ts given). Returns its ts."""
    client = get_client()
    first_ts: str | None = None
    for chunk in split_message(text):
        response = await client.chat_postMessage(
            channel=channel, text=chunk, thread_ts=thread_ts, unfurl_links=False
        )
        first_ts = first_ts or response.get("ts")
    return first_ts


async def update_message(channel: str, ts: str, text: str) -> None:
    """Replace a placeholder message with the final answer."""
    client = get_client()
    chunks = split_message(text)
    await client.chat_update(channel=channel, ts=ts, text=chunks[0])
    for extra in chunks[1:]:
        await client.chat_postMessage(channel=channel, text=extra, thread_ts=ts, unfurl_links=False)

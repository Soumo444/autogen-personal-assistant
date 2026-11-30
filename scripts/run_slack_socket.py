"""Slack Socket Mode: no public URL, no ngrok, no tunnel.

Run:  python -m scripts.run_slack_socket
Needs SLACK_BOT_TOKEN (xoxb-) and SLACK_APP_TOKEN (xapp-).
"""

from __future__ import annotations

import asyncio
import logging

from slack_sdk.socket_mode.aiohttp import SocketModeClient
from slack_sdk.socket_mode.request import SocketModeRequest
from slack_sdk.socket_mode.response import SocketModeResponse
from slack_sdk.web.async_client import AsyncWebClient

from app.agents.personal_agents import orchestrator
from app.config import settings
from app.services.llm import provider_summary
from app.services.logging_service import configure_logging
from app.services.slack_handler import handle_slack_event, is_actionable_event

logger = logging.getLogger(__name__)


async def main() -> None:
    configure_logging()

    if not settings.slack_bot_token or not settings.slack_app_token:
        raise SystemExit(
            "Socket Mode needs SLACK_BOT_TOKEN (xoxb-) and SLACK_APP_TOKEN (xapp-).\n"
            "Create the app token under: Slack app -> Basic Information -> App-Level Tokens."
        )

    info = provider_summary()
    if not info["configured"]:
        raise SystemExit(
            f"LLM not configured ({info['provider']}). {info['how_to_get']}"
        )

    await orchestrator.start()
    client = SocketModeClient(
        app_token=settings.slack_app_token,
        web_client=AsyncWebClient(token=settings.slack_bot_token),
    )

    async def process(socket_client: SocketModeClient, request: SocketModeRequest) -> None:
        # Always acknowledge within 3 seconds.
        await socket_client.send_socket_mode_response(
            SocketModeResponse(envelope_id=request.envelope_id)
        )
        if request.type != "events_api":
            return
        event = (request.payload or {}).get("event", {}) or {}
        if is_actionable_event(event):
            asyncio.create_task(handle_slack_event(event))

    client.socket_mode_request_listeners.append(process)

    await client.connect()
    print(
        f"Slack Socket Mode connected | provider={info['provider']} "
        f"model={info['model']} | Ctrl+C to stop"
    )
    try:
        await asyncio.Event().wait()
    finally:
        await client.disconnect()
        await orchestrator.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

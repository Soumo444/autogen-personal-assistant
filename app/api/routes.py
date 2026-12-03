"""HTTP routes: health, info, chat, agent metadata, Slack Events API."""

from __future__ import annotations

import json
import logging
import os
import time

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.agents.personal_agents import orchestrator
from app.api.auth import require_user
from app.api.google_oauth import hydrate_session, is_owner_device, resolve_uid
from app.config import settings
from app.services import google_auth, slack_service
from app.services.llm import provider_summary
from app.services.slack_handler import handle_slack_event, is_actionable_event

logger = logging.getLogger(__name__)

router = APIRouter()

# Rolling one-minute window per client IP. Only meaningful when the endpoint is
# public: it keeps one visitor (or a bot) from draining the shared free LLM quota.
_CHAT_HITS: dict[str, list[float]] = {}


def _chat_rate_ok(ip: str) -> bool:
    now = time.monotonic()
    hits = [t for t in _CHAT_HITS.get(ip, ()) if now - t < 60.0]
    if len(hits) >= settings.chat_max_per_minute:
        _CHAT_HITS[ip] = hits
        return False
    hits.append(now)
    _CHAT_HITS[ip] = hits
    if len(_CHAT_HITS) > 2000:  # crude bound on memory for a long-running server
        for stale in [k for k, v in _CHAT_HITS.items() if not v]:
            _CHAT_HITS.pop(stale, None)
    return True


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str = Field(default="api", max_length=128)


class ChatResponse(BaseModel):
    reply: str
    session_id: str


# ---------------------------------------------------------------- core API
@router.get("/health", tags=["system"])
async def health() -> dict:
    provider = provider_summary()
    return {
        "status": "ok",
        "provider": provider["provider"],
        "model": provider["model"],
        "llm_configured": provider["configured"],
        "slack_configured": not settings.missing_for_slack(),
        "google_configured": not settings.missing_for_google(),
    }


@router.get("/info", tags=["system"])
async def info() -> dict:
    # Render injects the deployed commit, which makes "is my fix live?" a one-liner.
    commit = (os.environ.get("RENDER_GIT_COMMIT") or "").strip()[:7]
    return {"name": "AutoGen Personal Assistant", "commit": commit, **provider_summary()}


@router.get("/probe-search", include_in_schema=False)
async def probe_search(request: Request, q: str) -> dict:
    """TEMPORARY diagnostic: which search providers work from this host's IP."""
    import asyncio

    from app.tools import search_probe as probe

    expected = os.environ.get("PROBE_KEY", "")
    if not expected or request.headers.get("x-probe-key") != expected:
        raise HTTPException(status_code=404, detail="Not found")

    candidates = {
        "mojeek": probe.mojeek,
        "lite_ddg": probe.lite_ddg,
        "bing_html": probe.bing_html,
        "searx": probe.searx,
        "qwant": probe.qwant,
        "marginalia": probe.marginalia,
        "jina_plain": probe.jina_plain,
    }
    out: dict[str, dict] = {}
    for name, func in candidates.items():
        started = time.monotonic()
        try:
            rows = await asyncio.wait_for(asyncio.to_thread(func, q, 5), timeout=25)
            out[name] = {
                "ok": True,
                "n": len(rows),
                "s": round(time.monotonic() - started, 1),
                "first": (rows[0].get("title") or "")[:70] if rows else "",
                "url": (rows[0].get("url") or "")[:80] if rows else "",
                "raw": "" if rows else probe.LAST.get(name, "")[:1500],
            }
        except Exception as exc:
            out[name] = {
                "ok": False,
                "err": f"{type(exc).__name__}: {str(exc)[:90]}",
                "s": round(time.monotonic() - started, 1),
            }
    return {"query": q, "providers": out}


@router.get("/agents", tags=["system"])
async def list_agents(_: str = Depends(require_user)) -> dict:
    await orchestrator.start()
    return orchestrator.describe()


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(
    request: ChatRequest,
    http: Request,
    user: str = Depends(require_user),
) -> ChatResponse:
    uid = resolve_uid(user)
    # A free Render deploy wipes the token files; the encrypted browser cookie
    # restores this visitor's sign-in so they are not asked to reconnect.
    if uid:
        uid = hydrate_session(http) or uid
    ip = http.client.host if http.client else "unknown"
    if not _chat_rate_ok(ip):
        raise HTTPException(
            status_code=429,
            detail=(
                f"Too many messages from this address (limit "
                f"{settings.chat_max_per_minute}/minute). Wait a minute and try again."
            ),
        )
    if uid and not google_auth.has_user_token(uid) and is_owner_device(http):
        # The owner's own machine: reuse .secrets/token.json so the local UI
        # needs no extra click. Never true for a tunnel/remote visitor.
        uid = None
    logger.info("HTTP chat | session=%s | google=%s", request.session_id, uid or "owner")
    try:
        reply = await orchestrator.run(request.message, request.session_id, user=uid)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return ChatResponse(reply=reply, session_id=request.session_id)


# ------------------------------------------------------------- Slack entry
@router.post("/slack/events", tags=["slack"])
async def slack_events(request: Request, background: BackgroundTasks) -> dict:
    body = await request.body()
    timestamp = request.headers.get("x-slack-request-timestamp", "")
    signature = request.headers.get("x-slack-signature", "")

    if not slack_service.verify_signature(body, timestamp, signature):
        raise HTTPException(status_code=401, detail="Invalid Slack signature")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON") from None

    if payload.get("type") == "url_verification":
        return {"challenge": payload.get("challenge", "")}

    event = payload.get("event") or {}
    if is_actionable_event(event):
        # Ack in milliseconds; run the agents in the background.
        background.add_task(handle_slack_event, event)

    return {"ok": True}

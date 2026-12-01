"""FastAPI application entry point.

Serves the built-in web chat at /, the JSON API at /chat, and the Slack
Events endpoint at /slack/events.

Run with:  python -m scripts.run_dev
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.agents.personal_agents import orchestrator
from app.api import auth, google_oauth, routes
from app.config import BASE_DIR
from app.services.logging_service import configure_logging

UI_FILE = BASE_DIR / "app" / "static" / "index.html"
PRIVACY_FILE = BASE_DIR / "app" / "static" / "privacy.html"
TERMS_FILE = BASE_DIR / "app" / "static" / "terms.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    # Agents are built lazily on the first request so / and /health work
    # even before a provider key is present.
    yield
    await orchestrator.stop()


app = FastAPI(
    title="AutoGen Personal Assistant",
    description=(
        "MagenticOneGroupChat orchestrating Gmail, Calendar, Weather and Search agents, "
        "reachable over Slack and a JWT-protected HTTP API. Runs on free LLM tiers."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.include_router(auth.router)
app.include_router(google_oauth.router)
app.include_router(routes.router)


# The UI is a single mutable HTML file: never let a phone keep an old copy
# after a deploy. Revalidating costs one conditional request on reload.
_NO_CACHE = {"Cache-Control": "no-cache, must-revalidate"}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def ui() -> HTMLResponse:
    return HTMLResponse(UI_FILE.read_text(encoding="utf-8"), headers=_NO_CACHE)


@app.get("/privacy", response_class=HTMLResponse, include_in_schema=False)
async def privacy() -> HTMLResponse:
    return HTMLResponse(PRIVACY_FILE.read_text(encoding="utf-8"), headers=_NO_CACHE)


@app.get("/terms", response_class=HTMLResponse, include_in_schema=False)
async def terms() -> HTMLResponse:
    return HTMLResponse(TERMS_FILE.read_text(encoding="utf-8"), headers=_NO_CACHE)

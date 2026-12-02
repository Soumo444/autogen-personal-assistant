"""Per-user "Continue with Google" sign-in.

Each browser gets an anonymous session cookie (``ag_sid``). When a visitor
clicks *Connect Google*, they authorise the app once and Google returns a code
to ``/auth/google/callback``; the resulting refresh token is stored per session
in ``.secrets/users/<sid>.json``.

Consequences:

* Visitor A can only ever read A's Gmail and A's calendar.
* The owner's Slack/script token in ``.secrets/token.json`` is never handed to a
  browser session, so sharing the site does not leak the owner's mailbox.
* No visitor needs a Google Cloud project of their own - they only see the
  normal Google consent screen.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse

from app.config import settings
from app.services import google_auth, token_vault

logger = logging.getLogger(__name__)

router = APIRouter(tags=["google"])

SID_COOKIE = "ag_sid"
STATE_COOKIE = "ag_oauth_state"
REDIRECT_COOKIE = "ag_oauth_redirect"
VERIFIER_COOKIE = "ag_oauth_verifier"
TOKEN_COOKIE = token_vault.COOKIE
_SID_RE = re.compile(r"^[a-f0-9]{32}$")
_COOKIE_MAX_AGE = 60 * 60 * 24 * 30  # 30 days


# --------------------------------------------------------------------------- #
#  Session cookie helpers
# --------------------------------------------------------------------------- #
def _cookie_kwargs(request: Request) -> dict[str, Any]:
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    return {
        "httponly": True,
        "samesite": "lax",
        "secure": secure,
        "max_age": _COOKIE_MAX_AGE,
        "path": "/",
    }


def ensure_session(request: Request, response: Response) -> str:
    """Return this browser's session id, creating the cookie when absent."""
    sid = request.cookies.get(SID_COOKIE, "")
    if not _SID_RE.match(sid):
        sid = secrets.token_hex(16)
    response.set_cookie(SID_COOKIE, sid, **_cookie_kwargs(request))
    return sid


def current_session(request: Request) -> str:
    sid = request.cookies.get(SID_COOKIE, "")
    return sid if _SID_RE.match(sid) else ""


def hydrate_session(request: Request) -> str:
    """Rebuild a wiped token file from the visitor's encrypted cookie.

    A free Render service loses its disk on every deploy. The OAuth callback
    keeps a sealed copy in the browser, so this restores sign-in silently
    instead of asking the visitor to connect Google again.
    """
    sid = current_session(request)
    if not sid or google_auth.has_user_token(sid):
        return sid
    sealed = request.cookies.get(TOKEN_COOKIE, "")
    payload = token_vault.open_for(sid, sealed)
    if payload:
        google_auth.restore_user_token(sid, payload)
    return sid


def _normalise_loopback_host(host: str) -> str:
    """Google's client has ``http://localhost:PORT`` registered, not ``127.0.0.1``.

    Without this, opening the UI at http://127.0.0.1:8000 and clicking Connect
    Google ends in ``redirect_uri_mismatch``. Proxy hosts (Render, tunnels) are
    passed through untouched.
    """
    if host.startswith("[::1]"):
        return "localhost" + host[len("[::1]") :]
    name, sep, port = host.partition(":")
    if name == "127.0.0.1":
        return "localhost" + sep + port
    return host


def _base_url(request: Request) -> str:
    if settings.public_base_url:
        return settings.public_base_url.rstrip("/")
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    forwarded = request.headers.get("x-forwarded-host")
    host = forwarded or request.headers.get("host") or request.url.netloc
    if not forwarded:
        host = _normalise_loopback_host(host)
    return f"{proto}://{host}"


def redirect_uri(request: Request) -> str:
    return _base_url(request) + "/auth/google/callback"


# --------------------------------------------------------------------------- #
#  OAuth flow
# --------------------------------------------------------------------------- #
def _client_secret_file():
    web = settings.path(settings.google_web_client_secret_file)
    if web.exists():
        return web
    return settings.path(settings.google_client_secret_file)


def _env_client_config() -> dict | None:
    """Hosts without a writable checkout (Render, Docker) pass the JSON instead.

    ``GOOGLE_CLIENT_SECRET_JSON`` holds the same object as the downloaded file,
    so no secret ever has to be committed to the repository.
    """
    raw = os.environ.get("GOOGLE_CLIENT_SECRET_JSON", "").strip()
    if not raw:
        return None
    try:
        config = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("GOOGLE_CLIENT_SECRET_JSON is not valid JSON; ignoring it")
        return None
    if isinstance(config, dict) and ("web" in config or "installed" in config):
        return config
    logger.warning("GOOGLE_CLIENT_SECRET_JSON has no 'web'/'installed' section")
    return None


def _load_client_config() -> dict:
    from_env = _env_client_config()
    if from_env is not None:
        return from_env
    path = _client_secret_file()
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Google OAuth client is missing. Save the downloaded JSON to "
                f"{path} (see .secrets/README.txt), or set GOOGLE_CLIENT_SECRET_JSON."
            ),
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _flow(uri: str, code_verifier: str | None = None):
    from google_auth_oauthlib.flow import Flow

    flow = Flow.from_client_config(
        _load_client_config(),
        scopes=settings.scopes,
        redirect_uri=uri,
        autogenerate_code_verifier=False,
    )
    # The flow object is recreated on the callback, so the PKCE verifier travels
    # in an HttpOnly cookie instead of in process memory.
    flow.code_verifier = code_verifier
    return flow


def _page(title: str, message: str, status: int = 200) -> HTMLResponse:
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#04060e;
color:#e9efff;font:16px/1.6 "Segoe UI",system-ui,sans-serif}}
.card{{max-width:520px;margin:24px;padding:28px 30px;border-radius:22px;
background:linear-gradient(180deg,rgba(24,33,60,.92),rgba(12,17,34,.96));
border:1px solid rgba(126,156,255,.28);box-shadow:0 40px 90px -40px #000}}
h1{{margin:0 0 10px;font-size:20px}}
p{{margin:0 0 18px;color:#a9b8dc;font-size:14px}}
a{{display:inline-block;padding:11px 18px;border-radius:12px;text-decoration:none;
font-weight:700;color:#04101f;background:linear-gradient(140deg,#9ef0ff,#4fd1ff 45%,#8b6bff)}}
code{{background:rgba(126,156,255,.14);padding:2px 6px;border-radius:6px;font-size:12.5px}}
</style></head><body><div class="card"><h1>{title}</h1><p>{message}</p>
<a href="/">Back to the assistant</a></div></body></html>"""
    return HTMLResponse(html, status_code=status)


@router.get("/auth/google/start", include_in_schema=False)
async def google_start(request: Request) -> Response:
    """Redirect the browser to Google's consent screen."""
    bootstrap = Response()
    sid = ensure_session(request, bootstrap)

    uri = redirect_uri(request)
    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(64)
    try:
        flow = _flow(uri, code_verifier=verifier)
    except HTTPException as exc:
        return _page("Google is not configured", str(exc.detail), status=503)
    except Exception as exc:  # malformed client json
        logger.exception("Could not build the Google OAuth flow")
        return _page("Google is not configured", f"{type(exc).__name__}: {exc}", status=503)

    try:
        url, _ = flow.authorization_url(
            access_type="offline",
            prompt="consent",
            include_granted_scopes="true",
            state=state,
            login_hint=google_auth.user_email(sid) or None,
        )
    except Exception as exc:
        logger.exception("Could not build the Google authorization URL")
        return _page("Google sign-in failed", f"{type(exc).__name__}: {exc}", status=500)

    response = RedirectResponse(url, status_code=307)
    kwargs = _cookie_kwargs(request)
    response.set_cookie(SID_COOKIE, sid, **kwargs)
    response.set_cookie(STATE_COOKIE, state, **{**kwargs, "max_age": 600})
    response.set_cookie(REDIRECT_COOKIE, uri, **{**kwargs, "max_age": 600})
    response.set_cookie(VERIFIER_COOKIE, verifier, **{**kwargs, "max_age": 600})
    return response


@router.get("/auth/google/callback", include_in_schema=False)
async def google_callback(
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
) -> Response:
    """Finish the OAuth exchange and store the token for this session."""
    if error:
        if error == "access_denied":
            return _page(
                "Google blocked this sign-in",
                "Google stopped the request before it reached this app because the app "
                "is still in <b>Testing</b> mode, and this account is not on its "
                "test-user list.<br><br>"
                "<b>One-time fix for everyone (recommended):</b> Google Cloud Console -> "
                "<i>Google Auth Platform</i> -> <b>Audience</b> -> "
                "<b>Publish app</b>. After that any Google account can sign in by "
                "clicking <i>Advanced -> Go to assistant (unsafe)</i> on Google's "
                "warning screen. No verification, no test-user list, up to 100 users.<br><br>"
                "<b>Or just this one account:</b> same page -> <b>Test users</b> -> "
                "<b>+ Add users</b> -> add the Gmail address -> Save.<br><br>"
                "Then click <i>Connect Google</i> again.",
                status=403,
            )
        return _page("Google sign-in cancelled", f"Google returned: {error}", status=400)

    sid = current_session(request)
    if not sid:
        return _page(
            "Session expired",
            "The sign-in link was opened without the browser session cookie. "
            "Start again from the assistant page.",
            status=400,
        )

    expected = request.cookies.get(STATE_COOKIE, "")
    if not expected or not secrets.compare_digest(state, expected):
        return _page(
            "Sign-in check failed",
            "The security check (state) did not match. Start the sign-in again from the assistant page.",
            status=400,
        )

    if not code:
        return _page("Sign-in failed", "Google did not return an authorization code.", status=400)

    uri = request.cookies.get(REDIRECT_COOKIE) or redirect_uri(request)
    try:
        flow = _flow(uri, code_verifier=request.cookies.get(VERIFIER_COOKIE) or None)
        await google_auth.run_google(lambda: flow.fetch_token(code=code))
        creds = flow.credentials
    except Exception as exc:
        logger.exception("Google token exchange failed")
        hint = ""
        if "redirect_uri_mismatch" in str(exc):
            hint = (
                f"<br><br>Add <code>{uri}</code> to <b>Authorized redirect URIs</b> "
                "for this OAuth client in Google Cloud Console, then try again."
            )
        return _page("Could not finish sign-in", f"{type(exc).__name__}: {exc}{hint}", status=400)

    email = ""
    try:
        email = await google_auth.run_google(lambda: _profile_email(creds))
    except Exception:  # pragma: no cover - cosmetic only
        logger.warning("Could not read the Google profile e-mail", exc_info=True)

    google_auth.save_user_token(sid, creds, email)

    response = RedirectResponse("/?google=connected", status_code=303)
    sealed = token_vault.seal(sid, google_auth.user_token_payload(sid) or {})
    if sealed:
        # Survives the next redeploy, when Render wipes the disk.
        response.set_cookie(TOKEN_COOKIE, sealed, **_cookie_kwargs(request))
    response.delete_cookie(STATE_COOKIE, path="/")
    response.delete_cookie(REDIRECT_COOKIE, path="/")
    response.delete_cookie(VERIFIER_COOKIE, path="/")
    return response


def _profile_email(creds) -> str:
    from googleapiclient.discovery import build

    service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    return str(service.users().getProfile(userId="me").execute().get("emailAddress") or "")


# --------------------------------------------------------------------------- #
#  Status / disconnect (cookie-based, so the page can call them without a token)
# --------------------------------------------------------------------------- #
@router.get("/auth/google/status")
async def google_status(request: Request) -> dict:
    sid = hydrate_session(request)
    owner_mode = is_owner_device(request) and settings.path(settings.google_token_file).exists()
    return {
        "connected": google_auth.has_user_token(sid),
        "email": google_auth.user_email(sid),
        "owner_mode": owner_mode,
        "available": _env_client_config() is not None or _client_secret_file().exists(),
    }


@router.post("/auth/google/disconnect")
async def google_disconnect(request: Request, response: Response) -> dict:
    sid = current_session(request)
    if sid:
        google_auth.mark_revoked(sid)
        google_auth.clear_user_token(sid)
    # Overwrite as well as expire: a client that ignores Max-Age still ends up
    # holding a value that cannot decrypt, so access cannot be restored.
    response.set_cookie(
        TOKEN_COOKIE,
        "revoked",
        **{**_cookie_kwargs(request), "max_age": 0},
    )
    return {"connected": False}


def resolve_uid(subject: str) -> str | None:
    """Map an API token subject to a Google token bucket.

    ``None`` means "the owner's token" and is used by Slack and scripts. Browser
    sessions get their own bucket, so one visitor can never reach another's mail.
    """
    if not subject or subject == settings.api_user:
        return None
    return subject


_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_PROXY_HEADERS = (
    "x-forwarded-for",
    "x-forwarded-host",
    "x-real-ip",
    "forwarded",
    "cf-connecting-ip",
    "ngrok-skip-browser-warning",
)


def is_owner_device(request: Request) -> bool:
    """True only for a direct loopback browser (no tunnel/proxy in front)."""
    if not settings.google_owner_fallback or settings.public_base_url:
        return False
    for header in _PROXY_HEADERS:
        if request.headers.get(header):
            return False
    host = request.client.host if request.client else ""
    return host in _LOCAL_HOSTS

"""Google OAuth2 credentials — owner token plus per-user web sessions.

Two identities exist:

* **owner** — the token produced by ``scripts/google_oauth_setup`` and stored in
  ``.secrets/token.json``. Used by Slack and by scripts.
* **user** — a browser session that signed in through ``/auth/google/start``.
  Its token is stored in ``.secrets/users/<uid>.json`` and only that session can
  use it.

The orchestrator runs one task at a time (it holds a lock), so the "active user"
is a process-wide pointer set for the duration of a run. Tools read it through
``get_service()``, which keeps every mailbox isolated.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

from app.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="google-api")

_active_uid: str | None = None
_cache: dict[str | None, Credentials] = {}
_services: dict[tuple[str | None, str, str], Any] = {}


class GoogleNotConnected(RuntimeError):
    """Raised when no Google account is available for the current session."""


# --------------------------------------------------------------------------- #
#  Active user (set by the HTTP layer for the duration of one run)
# --------------------------------------------------------------------------- #
def set_active_user(uid: str | None) -> None:
    global _active_uid
    _active_uid = uid or None


def clear_active_user() -> None:
    set_active_user(None)


def clear_cache() -> None:
    """Drop every cached credential/service (sync, for tests and resets)."""
    _cache.clear()
    _services.clear()


def active_user() -> str | None:
    return _active_uid


# --------------------------------------------------------------------------- #
#  Per-user token storage
# --------------------------------------------------------------------------- #
def _users_dir():
    path = settings.path(settings.google_users_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _user_file(uid: str):
    # Strict allow-list: a session id is hex, so anything else is rejected
    # rather than rewritten (no path traversal, no surprising collisions).
    safe = uid or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", safe):
        raise ValueError("Invalid user id")
    return _users_dir() / f"{safe}.json"


def save_user_token(uid: str, creds: Credentials, email: str = "") -> None:
    payload = {"token": json.loads(creds.to_json()), "email": email}
    path = _user_file(uid)
    path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    clear_revoked(uid)
    _cache.pop(uid, None)
    _services.pop((uid, "gmail", "v1"), None)
    _services.pop((uid, "calendar", "v3"), None)
    logger.info("Stored Google token for session %s (%s)", uid[:8], email or "no email")


def user_token_payload(uid: str | None) -> dict[str, Any] | None:
    """The stored token dict for a session, if any (used by the cookie vault)."""
    if not uid:
        return None
    try:
        path = _user_file(uid)
    except ValueError:
        return None
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    token = data.get("token") if isinstance(data, dict) else None
    if not isinstance(token, dict):
        return None
    return {"token": token, "email": str(data.get("email") or "")}


def restore_user_token(uid: str, payload: dict[str, Any]) -> bool:
    """Rebuild a session token file from an encrypted browser cookie.

    Only used when the on-disk copy is gone (a redeploy wiped it), so a newer
    token that was just refreshed is never overwritten.
    """
    if not uid or not isinstance(payload, dict):
        return False
    token = payload.get("token")
    if not isinstance(token, dict) or not token.get("refresh_token"):
        return False
    try:
        path = _user_file(uid)
    except ValueError:
        return False
    if path.exists():
        return False
    if _revoked_file(uid).exists():
        return False
    data = {"token": token, "email": str(payload.get("email") or "")}
    try:
        path.write_text(json.dumps(data), encoding="utf-8")
        path.chmod(0o600)
    except OSError:
        logger.warning("Could not restore the Google token for session %s", uid[:8])
        return False
    _cache.pop(uid, None)
    logger.info("Restored Google token for session %s from the browser cookie", uid[:8])
    return True


def _revoked_file(uid: str):
    return _user_file(uid).with_suffix(".revoked")


def mark_revoked(uid: str) -> None:
    """Remember that this session clicked Disconnect.

    Without this, a browser that ignores ``Max-Age=0`` could hand the encrypted
    cookie back on the next request and silently undo the sign-out.
    """
    try:
        path = _revoked_file(uid)
    except ValueError:
        return
    try:
        path.write_text("1", encoding="utf-8")
        path.chmod(0o600)
    except OSError:
        logger.warning("Could not record the Google disconnect for session %s", uid[:8])


def clear_revoked(uid: str) -> None:
    try:
        path = _revoked_file(uid)
    except ValueError:
        return
    if path.exists():
        path.unlink()


def clear_user_token(uid: str) -> None:
    path = _user_file(uid)
    if path.exists():
        path.unlink()
    _cache.pop(uid, None)
    _services.pop((uid, "gmail", "v1"), None)
    _services.pop((uid, "calendar", "v3"), None)


def has_user_token(uid: str | None) -> bool:
    if not uid:
        return False
    try:
        return _user_file(uid).exists()
    except ValueError:
        return False


def user_email(uid: str | None) -> str:
    if not uid:
        return ""
    try:
        path = _user_file(uid)
        if not path.exists():
            return ""
        return str(json.loads(path.read_text(encoding="utf-8")).get("email") or "")
    except (OSError, ValueError, json.JSONDecodeError):
        return ""


# --------------------------------------------------------------------------- #
#  Credential loading
# --------------------------------------------------------------------------- #
def _load_user_credentials(uid: str) -> Credentials:
    path = _user_file(uid)
    if not path.exists():
        raise GoogleNotConnected(
            "Google is not connected for this browser session. "
            "Click 'Connect Google' to sign in with your own account."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    creds = Credentials.from_authorized_user_info(data["token"], settings.scopes)

    if creds.expired and creds.refresh_token:
        logger.info("Refreshing Google credentials for session %s", uid[:8])
        try:
            creds.refresh(Request())
        except Exception as exc:
            # Revoked or expired refresh token: say what the user can do, not
            # what Google's exception class is called.
            logger.info("Google refresh failed for session %s: %s", uid[:8], type(exc).__name__)
            raise GoogleNotConnected(
                "Your Google access expired or was revoked. Click 'Connect Google' to sign in again."
            ) from exc
        save_user_token(uid, creds, data.get("email", ""))
    if not creds.valid:
        raise GoogleNotConnected(
            "Your Google session expired. Click 'Connect Google' to sign in again."
        )
    return creds


def _load_owner_credentials() -> Credentials:
    token_path = settings.path(settings.google_token_file)
    if not token_path.exists():
        raise GoogleNotConnected(
            "Google is not connected. Run: python -m scripts.google_oauth_setup"
        )
    creds = Credentials.from_authorized_user_file(str(token_path), settings.scopes)
    if creds.expired and creds.refresh_token:
        logger.info("Refreshing the owner Google token")
        try:
            creds.refresh(Request())
        except Exception as exc:
            logger.info("Owner Google refresh failed: %s", type(exc).__name__)
            raise GoogleNotConnected(
                "The saved Google account needs to be reconnected. "
                "Click 'Connect Google' to sign in again."
            ) from exc
        token_path.write_text(creds.to_json(), encoding="utf-8")
    if not creds.valid:
        raise GoogleNotConnected(
            "The owner Google token is invalid. Run: python -m scripts.google_oauth_setup"
        )
    return creds


def _load_credentials() -> Credentials:
    uid = _active_uid
    cached = _cache.get(uid)
    if cached is not None and cached.valid:
        return cached
    creds = _load_user_credentials(uid) if uid else _load_owner_credentials()
    _cache[uid] = creds
    return creds


async def run_google(fn: Callable[[], T]) -> T:
    """Run a blocking Google SDK call on the dedicated worker thread."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, fn)


async def get_credentials(force: bool = False) -> Credentials:
    uid = _active_uid
    if force:
        _cache.pop(uid, None)
    cached = _cache.get(uid)
    if cached is not None and cached.valid and not force:
        return cached
    return await run_google(_load_credentials)


async def get_service(name: str, version: str) -> Any:
    """Return a cached, authorised discovery service for the active identity."""
    uid = _active_uid
    key = (uid, name, version)
    if key in _services:
        return _services[key]

    creds = await get_credentials()

    def _build() -> Any:
        from googleapiclient.discovery import build

        return build(name, version, credentials=creds, cache_discovery=False)

    service = await run_google(_build)
    _services[key] = service
    return service


async def clear_credentials() -> None:
    """Forget every cached credential (tests and explicit sign-out)."""
    _cache.clear()
    _services.clear()
    logger.info("Google credential cache cleared")

"""Encrypted copies of a visitor's Google token that survive a redeploy.

Render's free plan keeps the checkout on an ephemeral disk, so the per-session
files in ``.secrets/users`` are wiped on every deploy. Without a fallback, every
visitor would silently see "Google is not connected" after each release.

The OAuth callback therefore also writes an encrypted copy into that visitor's
own browser as an HttpOnly cookie. Properties:

* Nothing extra is stored on the server, so a wipe costs nothing.
* The cookie is encrypted with ``JWT_SECRET`` (a stable Render value) using
  Fernet; without the server secret it is opaque.
* The payload is bound to the browser's session id, so a copied cookie cannot be
  replayed from a different session.
* It is only used when the on-disk token is missing, so a freshly refreshed
  token always wins.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from app.config import settings

logger = logging.getLogger(__name__)

COOKIE = "ag_gtok"
MAX_AGE = 60 * 60 * 24 * 30  # 30 days, same as the session cookie
# Browsers drop cookies over ~4096 bytes; stay below it with headroom.
MAX_TOKEN_CHARS = 3800


def _key() -> bytes | None:
    secret = (settings.jwt_signing_key or "").strip()
    if not secret:
        return None
    # Fernet needs a 32-byte urlsafe-base64 key. Deriving it keeps the existing
    # JWT secret as the single thing to protect.
    digest = hashlib.sha256(f"google-token-vault:{secret}".encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def available() -> bool:
    return _key() is not None


def seal(uid: str, payload: dict[str, Any]) -> str:
    """Return the cookie value, or "" when the token cannot be protected."""
    key = _key()
    if not key or not uid or not payload:
        return ""
    blob = json.dumps({"u": uid, "p": payload}, separators=(",", ":")).encode("utf-8")
    try:
        token = Fernet(key).encrypt(blob).decode("ascii")
    except Exception:  # pragma: no cover - defensive
        logger.warning("Could not seal the Google token for the browser", exc_info=True)
        return ""
    if len(token) > MAX_TOKEN_CHARS:
        logger.warning("Google token cookie would be too large (%d chars)", len(token))
        return ""
    return token


def open_for(uid: str, token: str) -> dict[str, Any] | None:
    """Decrypt and verify a cookie value for this session id."""
    key = _key()
    if not key or not uid or not token:
        return None
    try:
        raw = Fernet(key).decrypt(token.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except (InvalidToken, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("u") != uid:
        return None
    payload = data.get("p")
    if not isinstance(payload, dict):
        return None
    token_data = payload.get("token")
    return payload if isinstance(token_data, dict) else None

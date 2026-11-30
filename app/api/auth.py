"""OAuth2 password-flow auth for the HTTP API.

Clients POST credentials to /auth/token and receive a short-lived JWT bearer
token. The local web UI uses GET /auth/local-token, which is loopback-only, so
opening http://127.0.0.1:8000 needs no credentials.

Slack does NOT use either (it has its own request-signing scheme).
"""

from __future__ import annotations

import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from app.api.google_oauth import ensure_session
from app.config import settings

router = APIRouter(tags=["auth"])

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")
ALGORITHM = "HS256"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _issue_token(subject: str) -> dict:
    expires = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    token = jwt.encode(
        {"sub": subject, "exp": expires, "iss": "autogen-assistant"},
        settings.jwt_signing_key,
        algorithm=ALGORITHM,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.jwt_expire_minutes * 60,
    }


@router.post("/auth/token")
async def issue_token(form: OAuth2PasswordRequestForm = Depends()) -> dict:
    """Exchange API_USER + API_KEY for a bearer token."""
    user_ok = hmac.compare_digest(form.username, settings.api_user)
    key_ok = hmac.compare_digest(form.password, settings.api_key)
    if not (user_ok and key_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _issue_token(form.username)


@router.get("/auth/local-token")
async def local_token(request: Request, response: Response) -> dict:
    """Zero-paste login for the web UI.

    Two ways in:

    * loopback browser (the normal local run, or a tunnel that proxies from it);
    * ``ALLOW_PUBLIC_TOKENS=true`` for a hosted deployment behind a proxy
      (Render and friends), where every request arrives from the proxy's IP.

    Disable the local path with ALLOW_LOCAL_TOKEN=false.

    The token subject is a per-browser session id, not the shared API user. That
    id is what keys the Google token, so two visitors never share a mailbox.
    """
    host = request.client.host if request.client else ""
    allowed = (settings.allow_local_token and host in LOCAL_HOSTS) or settings.allow_public_tokens
    if not allowed:
        raise HTTPException(status_code=403, detail="Local token login is disabled")
    sid = ensure_session(request, response)
    return _issue_token(sid)


async def require_user(token: str = Depends(oauth2_scheme)) -> str:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, settings.jwt_signing_key, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise credentials_error from None

    subject = payload.get("sub")
    if not subject:
        raise credentials_error
    return subject

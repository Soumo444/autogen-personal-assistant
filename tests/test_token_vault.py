"""Encrypted browser copy of a Google token (survives an ephemeral redeploy)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.services import google_auth, token_vault


@pytest.fixture()
def users_dir(tmp_path, monkeypatch):
    directory = tmp_path / "users"
    monkeypatch.setattr(config.settings, "google_users_dir", str(directory))
    google_auth.clear_cache()
    return directory


def _payload() -> dict:
    return {
        "token": {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "client_id": "cid",
            "client_secret": "secret",
            "token_uri": "https://oauth2.googleapis.com/token",
        },
        "email": "visitor@example.com",
    }


def test_seal_and_open_round_trip():
    sealed = token_vault.seal("a" * 32, _payload())
    assert sealed
    assert "refresh-token" not in sealed, "the cookie must not contain readable secrets"
    assert token_vault.open_for("a" * 32, sealed) == _payload()


def test_cookie_is_bound_to_one_session():
    sealed = token_vault.seal("a" * 32, _payload())
    assert token_vault.open_for("b" * 32, sealed) is None


def test_tampered_cookie_is_rejected():
    sealed = token_vault.seal("a" * 32, _payload())
    broken = sealed[:-4] + ("aaaa" if not sealed.endswith("aaaa") else "bbbb")
    assert token_vault.open_for("a" * 32, broken) is None
    assert token_vault.open_for("a" * 32, "not-a-fernet-token") is None


def test_oversized_token_is_skipped_instead_of_breaking_the_cookie():
    huge = {"token": {"refresh_token": "r" * 6000}, "email": "x@example.com"}
    assert token_vault.seal("a" * 32, huge) == ""


def test_restore_rebuilds_a_wiped_token_file(users_dir):
    uid = "c" * 32
    assert google_auth.restore_user_token(uid, _payload()) is True
    assert google_auth.has_user_token(uid)
    assert google_auth.user_email(uid) == "visitor@example.com"
    # A second restore must not overwrite a token that may have been refreshed.
    assert google_auth.restore_user_token(uid, {**_payload(), "email": "old@example.com"}) is False
    assert google_auth.user_email(uid) == "visitor@example.com"


def test_restore_ignores_a_token_without_a_refresh_token(users_dir):
    assert google_auth.restore_user_token("d" * 32, {"token": {"token": "short-lived"}}) is False
    assert not google_auth.has_user_token("d" * 32)


def test_status_reconnects_from_the_browser_cookie_after_a_redeploy(users_dir):
    with TestClient(app) as client:
        sid = client.get("/auth/local-token").cookies["ag_sid"]
        assert client.get("/auth/google/status").json()["connected"] is False

        # Simulate a deploy: the server file is gone, the browser cookie remains.
        sealed = token_vault.seal(sid, _payload())
        client.cookies.set(token_vault.COOKIE, sealed)

        status = client.get("/auth/google/status").json()

    assert status["connected"] is True
    assert status["email"] == "visitor@example.com"
    assert google_auth.has_user_token(sid)


def test_disconnect_also_forgets_the_browser_cookie(users_dir):
    with TestClient(app) as client:
        sid = client.get("/auth/local-token").cookies["ag_sid"]
        client.cookies.set(token_vault.COOKIE, token_vault.seal(sid, _payload()))
        client.get("/auth/google/status")

        client.post("/auth/google/disconnect")

        assert not google_auth.has_user_token(sid)
        assert client.get("/auth/google/status").json()["connected"] is False

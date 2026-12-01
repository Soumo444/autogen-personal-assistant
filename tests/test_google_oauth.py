"""Per-user Google sign-in: session isolation and OAuth plumbing (no network)."""

from __future__ import annotations

import json

import jwt
import pytest
from fastapi.testclient import TestClient
from google.oauth2.credentials import Credentials

from app import config
from app.api import google_oauth
from app.main import app
from app.services import google_auth

FAKE_CLIENT = {
    "web": {
        "client_id": "fake.apps.googleusercontent.com",
        "client_secret": "fake-secret",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost:8000/auth/google/callback"],
    }
}


@pytest.fixture()
def web_client(tmp_path, monkeypatch):
    path = tmp_path / "client_secret_web.json"
    path.write_text(json.dumps(FAKE_CLIENT), encoding="utf-8")
    monkeypatch.setattr(config.settings, "google_web_client_secret_file", str(path))
    return path


@pytest.fixture()
def users_dir(tmp_path, monkeypatch):
    directory = tmp_path / "users"
    monkeypatch.setattr(config.settings, "google_users_dir", str(directory))
    google_auth.clear_cache()
    return directory


def test_local_login_binds_token_to_a_browser_session():
    with TestClient(app) as client:
        response = client.get("/auth/local-token")
        sid = response.cookies.get("ag_sid")
        token = response.json()["access_token"]

    assert sid and len(sid) == 32
    payload = jwt.decode(token, config.settings.jwt_signing_key, algorithms=["HS256"])
    assert payload["sub"] == sid, "the token must identify the browser, not the shared API user"


def test_two_browsers_get_separate_google_buckets():
    with TestClient(app) as first, TestClient(app) as second:
        a = first.get("/auth/local-token").cookies["ag_sid"]
        b = second.get("/auth/local-token").cookies["ag_sid"]

    assert a != b
    assert google_oauth.resolve_uid(a) == a
    assert google_oauth.resolve_uid(b) == b


def test_api_key_clients_still_map_to_the_owner_token():
    assert google_oauth.resolve_uid(config.settings.api_user) is None
    assert google_oauth.resolve_uid("") is None


def test_status_is_disconnected_for_a_fresh_browser(users_dir):
    with TestClient(app) as client:
        response = client.get("/auth/google/status")

    assert response.status_code == 200
    assert response.json()["connected"] is False


def test_start_redirects_to_google_and_sets_state(web_client):
    with TestClient(app) as client:
        response = client.get("/auth/google/start", follow_redirects=False)
        state = response.cookies.get("ag_oauth_state")

    assert response.status_code in (302, 307)
    location = response.headers["location"]
    assert location.startswith("https://accounts.google.com/")
    assert "gmail.modify" in location and "calendar" in location
    assert state and f"state={state}" in location
    assert response.cookies.get("ag_sid")


def test_callback_rejects_a_forged_state(web_client, users_dir):
    with TestClient(app) as client:
        client.get("/auth/local-token")  # creates the session cookie
        client.cookies.set("ag_oauth_state", "real-state")
        response = client.get(
            "/auth/google/callback", params={"code": "abc", "state": "forged-state"}
        )

    assert response.status_code == 400
    assert "security check" in response.text.lower()


def test_tokens_are_isolated_per_session(users_dir):
    creds = Credentials(
        token="access",
        refresh_token="refresh",
        client_id="cid",
        client_secret="secret",
        token_uri="https://oauth2.googleapis.com/token",
        scopes=config.settings.scopes,
    )
    google_auth.save_user_token("a" * 32, creds, "alice@example.com")
    google_auth.save_user_token("b" * 32, creds, "bob@example.com")

    assert google_auth.has_user_token("a" * 32)
    assert google_auth.user_email("a" * 32) == "alice@example.com"
    assert google_auth.user_email("b" * 32) == "bob@example.com"

    google_auth.clear_user_token("a" * 32)
    assert not google_auth.has_user_token("a" * 32)
    assert google_auth.has_user_token("b" * 32), "signing out one visitor must not affect another"


def test_active_user_pointer_round_trip(users_dir):
    assert google_auth.active_user() is None
    google_auth.set_active_user("c" * 32)
    assert google_auth.active_user() == "c" * 32
    google_auth.clear_active_user()
    assert google_auth.active_user() is None


def test_invalid_user_id_cannot_escape_the_users_directory(users_dir):
    with pytest.raises(ValueError):
        google_auth.save_user_token("../../etc/passwd", Credentials(token="t"), "")


def test_owner_fallback_applies_only_to_a_direct_local_browser(tmp_path, monkeypatch):
    token = tmp_path / "token.json"
    token.write_text(
        '{"token":"t","refresh_token":"r","client_id":"c","client_secret":"s",'
        '"token_uri":"https://oauth2.googleapis.com/token"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(config.settings, "google_token_file", str(token))
    monkeypatch.setattr(config.settings, "google_owner_fallback", True)
    monkeypatch.setattr(config.settings, "public_base_url", "")

    with TestClient(app) as client:
        direct = client.get("/auth/google/status").json()
        behind_proxy = client.get(
            "/auth/google/status", headers={"x-forwarded-for": "203.0.113.9"}
        ).json()

    assert direct["owner_mode"] is True
    assert behind_proxy["owner_mode"] is False, "a tunnel visitor must not inherit the owner's mailbox"


def test_owner_fallback_is_off_once_a_public_url_is_configured(tmp_path, monkeypatch):
    token = tmp_path / "token.json"
    token.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config.settings, "google_token_file", str(token))
    monkeypatch.setattr(config.settings, "google_owner_fallback", True)
    monkeypatch.setattr(config.settings, "public_base_url", "https://assistant.example.com")

    with TestClient(app) as client:
        assert client.get("/auth/google/status").json()["owner_mode"] is False


def test_google_client_config_can_come_from_an_env_var(tmp_path, monkeypatch):
    """Render has no checkout, so the OAuth client JSON arrives as an env var."""
    monkeypatch.setattr(config.settings, "google_web_client_secret_file", str(tmp_path / "nope.json"))
    monkeypatch.setattr(config.settings, "google_client_secret_file", str(tmp_path / "none.json"))
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET_JSON", json.dumps(FAKE_CLIENT))

    config_dict = google_oauth._load_client_config()
    assert config_dict["web"]["client_id"] == FAKE_CLIENT["web"]["client_id"]

    with TestClient(app) as client:
        assert client.get("/auth/google/status").json()["available"] is True


def test_broken_env_client_config_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(config.settings, "google_client_secret_file", str(tmp_path / "none.json"))
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET_JSON", "{not json")
    assert google_oauth._env_client_config() is None


def test_loopback_redirect_uses_localhost_not_127(web_client, monkeypatch):
    """The OAuth client registers http://localhost:8000, never 127.0.0.1."""
    from urllib.parse import parse_qs, urlparse

    monkeypatch.setattr(config.settings, "public_base_url", "")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.get("/auth/google/start", follow_redirects=False)

    query = parse_qs(urlparse(response.headers["location"]).query)
    assert query["redirect_uri"][0] == "http://localhost:8000/auth/google/callback"


def test_proxy_host_is_not_rewritten(web_client, monkeypatch):
    from urllib.parse import parse_qs, urlparse

    monkeypatch.setattr(config.settings, "public_base_url", "")
    with TestClient(app, base_url="https://autogen-assistant.onrender.com") as client:
        response = client.get(
            "/auth/google/start",
            headers={"x-forwarded-host": "autogen-assistant.onrender.com", "x-forwarded-proto": "https"},
            follow_redirects=False,
        )

    query = parse_qs(urlparse(response.headers["location"]).query)
    assert query["redirect_uri"][0] == "https://autogen-assistant.onrender.com/auth/google/callback"

"""API-level tests using FastAPI's TestClient (no external calls)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import config
from app.main import app


def _client() -> TestClient:
    return TestClient(app)


def test_health():
    with _client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_requires_bearer_token():
    with _client() as client:
        response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 401


def test_token_flow_and_graceful_503(monkeypatch):
    monkeypatch.setattr(config.settings, "api_key", "test-key")
    monkeypatch.setattr(config.settings, "api_user", "assistant")
    monkeypatch.setattr(config.settings, "llm_provider", "openrouter")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "")  # force "not configured"

    with _client() as client:
        token_response = client.post(
            "/auth/token", data={"username": "assistant", "password": "test-key"}
        )
        assert token_response.status_code == 200
        token = token_response.json()["access_token"]

        bad = client.post("/auth/token", data={"username": "assistant", "password": "wrong"})
        assert bad.status_code == 401

        response = client.post(
            "/chat",
            json={"message": "what is the weather?"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert response.status_code == 503
    assert "OPENROUTER_API_KEY" in response.json()["detail"]


def test_web_ui_is_served():
    with _client() as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "AutoGen Personal Assistant" in response.text
    assert "/chat" in response.text
    # A phone must not keep a stale UI after a deploy.
    assert "no-cache" in response.headers["cache-control"]


def test_info_endpoint_reports_provider():
    with _client() as client:
        response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] in {"openrouter", "gemini", "groq", "ollama", "openai"}
    assert "model" in body


def test_slack_rejects_bad_signature():
    with _client() as client:
        response = client.post(
            "/slack/events",
            json={"type": "event_callback"},
            headers={"x-slack-request-timestamp": "123", "x-slack-signature": "v0=bad"},
        )
    assert response.status_code == 401


def test_slack_accepts_url_verification(monkeypatch):
    from app.services import slack_service

    monkeypatch.setattr(slack_service, "verify_signature", lambda *_: True)
    with _client() as client:
        response = client.post(
            "/slack/events",
            json={"type": "url_verification", "challenge": "abc123"},
            headers={"x-slack-request-timestamp": "123", "x-slack-signature": "v0=x"},
        )
    assert response.status_code == 200
    assert response.json() == {"challenge": "abc123"}


def test_local_token_login_needs_no_credentials():
    with _client() as client:
        response = client.get("/auth/local-token")
    assert response.status_code == 200
    body = response.json()
    assert body["access_token"]
    assert body["token_type"] == "bearer"


def test_local_token_can_be_disabled(monkeypatch):
    monkeypatch.setattr(config.settings, "allow_local_token", False)
    monkeypatch.setattr(config.settings, "allow_public_tokens", False)
    with _client() as client:
        response = client.get("/auth/local-token")
    assert response.status_code == 403


def test_public_tokens_let_a_hosted_deploy_log_in(monkeypatch):
    """Render puts a proxy in front, so no visitor request is ever loopback."""
    monkeypatch.setattr(config.settings, "allow_local_token", False)
    monkeypatch.setattr(config.settings, "allow_public_tokens", True)
    with TestClient(app, client=("203.0.113.7", 45678)) as client:
        response = client.get("/auth/local-token")
    assert response.status_code == 200
    assert response.json()["access_token"]


def test_public_tokens_stay_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "allow_local_token", False)
    monkeypatch.setattr(config.settings, "allow_public_tokens", False)
    with TestClient(app, client=("203.0.113.7", 45678)) as client:
        assert client.get("/auth/local-token").status_code == 403


def test_local_token_authorizes_protected_routes():
    with _client() as client:
        token = client.get("/auth/local-token").json()["access_token"]
        response = client.get("/agents", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["orchestrator"] == "MagenticOneGroupChat"


def test_chat_rate_limit_is_per_ip(monkeypatch):
    """A public chat endpoint must not let one caller drain the free LLM quota."""
    from app.api import routes

    monkeypatch.setattr(config.settings, "chat_max_per_minute", 2)
    routes._CHAT_HITS.clear()
    assert routes._chat_rate_ok("198.51.100.1") is True
    assert routes._chat_rate_ok("198.51.100.1") is True
    assert routes._chat_rate_ok("198.51.100.1") is False
    assert routes._chat_rate_ok("198.51.100.2") is True
    routes._CHAT_HITS.clear()

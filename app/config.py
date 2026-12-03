"""Central configuration. Everything is read from environment/.env once."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- LLM ----
    llm_provider: str = "openrouter"
    llm_model: str = "baidu/ernie-5.5-flash-preview:free"
    openrouter_api_key: str = ""
    openrouter_referer: str = "http://localhost:8000"
    # -1 = auto (3.5s between calls on free tiers, 0 on paid)
    llm_min_interval: float = -1.0
    llm_rate_limit_retries: int = 6
    # Automatic failover across free models/providers when one is rate-limited.
    llm_failover: bool = True
    llm_failover_rounds: int = 3
    llm_failover_backoff: float = 8.0
    # Opt in to Ollama in the failover chain (requires a local server).
    llm_include_ollama: bool = False
    gemini_api_key: str = ""
    groq_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str = ""
    openai_base_url: str | None = None

    # ---- Agent runtime ----
    max_turns: int = 12
    max_stalls: int = 2
    run_timeout_seconds: int = 300
    # Simple, single-intent requests skip Magentic-One's planner loop and go to a
    # one-agent path (1-2 model calls instead of 5-6). Big latency win.
    agent_fast_path: bool = True
    fast_path_max_chars: int = 400
    # A direct request that sends several emails needs one tool call per mail.
    # Too low a cap makes the agent stop halfway and ask the user to continue.
    agent_max_tool_iterations: int = 8
    direct_max_tool_iterations: int = 24
    # Per-conversation durable details (name, links, addresses), so a free-tier
    # sleep/restart does not make the assistant ask for them again.
    agent_facts_dir: str = ".secrets/facts"
    default_timezone: str = "UTC"

    # ---- Tools ----
    tavily_api_key: str = ""
    brave_api_key: str = ""
    serper_api_key: str = ""
    weather_units: str = "metric"

    # ---- Google ----
    google_scopes: str = (
        "https://www.googleapis.com/auth/gmail.modify,"
        "https://www.googleapis.com/auth/calendar"
    )
    google_client_secret_file: str = ".secrets/client_secret.json"
    google_token_file: str = ".secrets/token.json"
    # Per-user web sign-in (each visitor connects their own Gmail/Calendar).
    google_web_client_secret_file: str = ".secrets/client_secret_web.json"
    google_users_dir: str = ".secrets/users"
    google_oauth_port: int = 0
    # Public base URL used to build the OAuth redirect, e.g. https://you.ngrok-free.app
    # Leave empty to derive it from the incoming request (works on localhost).
    public_base_url: str = ""
    # On the owner's own machine (loopback, no proxy headers) an unconnected
    # browser falls back to the owner token in .secrets/token.json, so the local
    # UI keeps working with zero clicks. Set false when sharing publicly.
    google_owner_fallback: bool = True

    # ---- Slack ----
    slack_bot_token: str = ""
    slack_app_token: str = ""
    slack_signing_secret: str = ""
    slack_allowed_channel_ids: str = ""
    slack_max_chars: int = 3500

    # ---- HTTP API / OAuth2 ----
    api_user: str = "assistant"
    api_key: str = "change-me-to-a-long-random-string"
    jwt_secret: str = ""
    jwt_expire_minutes: int = 120
    # Let the local web UI log in without pasting API_KEY (loopback only).
    allow_local_token: bool = True
    # Hosted deployments (Render, Fly, a VPS) put a proxy in front, so the
    # request never looks local. This issues a per-browser session token to any
    # visitor; Google data stays isolated by the ag_sid session.
    allow_public_tokens: bool = False
    # Guard the shared free LLM quota when the chat endpoint is public.
    chat_max_per_minute: int = 12

    # ---- Logging ----
    log_dir: str = "logs"

    # ---------- helpers ----------
    @property
    def scopes(self) -> list[str]:
        return [s.strip() for s in self.google_scopes.split(",") if s.strip()]

    @property
    def allowed_channels(self) -> set[str]:
        return {c.strip() for c in self.slack_allowed_channel_ids.split(",") if c.strip()}

    @property
    def jwt_signing_key(self) -> str:
        # Falls back to the API key so a dev setup works with a single secret.
        return self.jwt_secret or self.api_key

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else BASE_DIR / p

    # ---------- readiness checks ----------
    def missing_for_slack(self) -> list[str]:
        missing = []
        if not self.slack_bot_token:
            missing.append("SLACK_BOT_TOKEN")
        if not self.slack_signing_secret:
            missing.append("SLACK_SIGNING_SECRET")
        return missing

    def missing_for_google(self) -> list[str]:
        """Hosted deploys pass the client JSON in the environment, not on disk."""
        import os

        if os.environ.get("GOOGLE_CLIENT_SECRET_JSON", "").strip():
            return []
        if self.path(self.google_web_client_secret_file).exists():
            return []
        return [] if self.path(self.google_client_secret_file).exists() else [
            str(self.path(self.google_client_secret_file))
        ]


settings = Settings()

"""Pre-flight check: what works now, and what is optional."""

from __future__ import annotations

import sys

from app.config import BASE_DIR, settings
from app.services.llm import PROVIDERS, provider_summary


def _line(ok: bool, label: str, detail: str = "") -> str:
    mark = "[ OK ]" if ok else "[MISS]"
    return f"{mark} {label:<26} {detail}"


def main() -> int:
    print("\nAutoGen Personal Assistant - setup check")
    print("=" * 70)
    print(_line(sys.version_info >= (3, 10) and sys.version_info < (3, 14), "Python", sys.version.split()[0]))
    print(_line((BASE_DIR / ".env").exists(), ".env", str(BASE_DIR / ".env")))

    try:
        import autogen_agentchat  # noqa: F401
        import autogen_ext  # noqa: F401
        import fastapi  # noqa: F401
        import slack_sdk  # noqa: F401
        import ddgs  # noqa: F401
        print(_line(True, "Dependencies", "autogen / fastapi / slack / ddgs"))
    except ImportError as exc:
        print(_line(False, "Dependencies", str(exc)))

    print("-" * 70)
    info = provider_summary()
    print(_line(info["configured"], f"LLM: {info['label']}", info["model"]))
    if not info["configured"]:
        print(f"       -> free key: {info['how_to_get']}")
    print(f"       switch with LLM_PROVIDER = {' | '.join(PROVIDERS)}")
    if info.get("failover"):
        chain = " -> ".join(info.get("candidates", []))
        print(f"       failover: {chain}")
        if len(info.get("candidates", [])) == 1:
            print("       add GEMINI_API_KEY or GROQ_API_KEY for cross-provider failover")

    print("-" * 70)
    print(_line(True, "Web search", "Tavily" if settings.tavily_api_key else "DuckDuckGo (no key needed)"))
    print(_line(True, "Weather", "Open-Meteo (no key needed)"))
    print(_line(not settings.missing_for_google(), "Google Gmail/Calendar",
                "connected" if not settings.missing_for_google() else "optional: .secrets/client_secret.json"))
    print(_line(not settings.missing_for_slack(), "Slack",
                "optional: SLACK_BOT_TOKEN (+ APP_TOKEN for socket mode)"))

    print("-" * 70)
    if not info["configured"]:
        print("One free key is all that's missing. Then run:")
        print("  python -m scripts.run_dev")
        return 1

    print("Ready. Start with:  python -m scripts.run_dev")
    print("Then open http://127.0.0.1:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

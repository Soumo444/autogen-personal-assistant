"""Run the agent team from the terminal, without Slack or FastAPI.

Usage:
    python -m scripts.smoke_test "What's the weather in Kathmandu tomorrow?"
    python -m scripts.smoke_test "Find my last 3 emails from Sarah"
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from app.agents.personal_agents import orchestrator
from app.services.logging_service import configure_logging

DEFAULT_TASK = "What is the weather in Kathmandu right now, and search the web for today's top technology news?"


async def _main(task: str) -> int:
    configure_logging()
    print(f"Task: {task}\n{'-' * 60}")
    try:
        answer = await orchestrator.run(task, session_id="smoke-test")
    except RuntimeError as exc:  # missing API key etc.
        print(f"Setup error: {exc}")
        return 1
    finally:
        await orchestrator.stop()

    print(answer)
    print("-" * 60)
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser(description="Smoke-test the multi-agent team")
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_main(args.task)))

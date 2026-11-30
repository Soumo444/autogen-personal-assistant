"""Structured logging for every agent interaction.

Console + app.log for humans, transcripts.jsonl for machine-readable replay.
This is the module the architecture diagram labels "Logger".
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from app.config import settings

_configured = False
logger = logging.getLogger("app")


def configure_logging(level: int = logging.INFO) -> None:
    """Idempotent logging setup."""
    global _configured
    if _configured:
        return

    log_dir = settings.path(settings.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        log_dir / "app.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    root.addHandler(file_handler)

    # Third-party chatter down.
    for noisy in ("httpx", "httpcore", "urllib3", "googleapiclient.discovery_cache"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


class AgentLogger:
    """Append-only transcript writer, one JSON object per line."""

    def __init__(self, log_dir: str | None = None) -> None:
        self._dir = settings.path(log_dir or settings.log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path: Path = self._dir / "transcripts.jsonl"

    def event(self, session_id: str, source: str, content: Any, **meta: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "source": source,
            "content": content,
            **meta,
        }
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:  # logging must never break a run
            logger.exception("Could not write transcript record")

    def run_started(self, session_id: str, task: str) -> None:
        self.event(session_id, "user", task, kind="run_started")
        logger.info("run started | session=%s | task=%s", session_id, task[:160])

    def run_finished(self, session_id: str, answer: str, ok: bool = True) -> None:
        self.event(session_id, "orchestrator", answer, kind="run_finished", ok=ok)
        logger.info("run finished | session=%s | ok=%s | %s", session_id, ok, answer[:160])


agent_logger = AgentLogger()

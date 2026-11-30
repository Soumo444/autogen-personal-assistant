"""Search fallback tests (no network)."""

from __future__ import annotations

import asyncio

from app import config
import importlib

module = importlib.import_module("app.tools.search_tools")
from app.tools.search_tools import search_tools


def test_duckduckgo_fallback_when_no_tavily_key(monkeypatch):
    monkeypatch.setattr(config.settings, "tavily_api_key", "")
    monkeypatch.setattr(
        module, "_duckduckgo_sync", lambda q, n: [{"title": "Example", "href": "https://example.com", "body": "snippet"}]
    )

    out = asyncio.run(search_tools.search_web("python asyncio", 3))
    assert "DuckDuckGo" in out
    assert "https://example.com" in out
    assert "snippet" in out


def test_empty_query_is_rejected():
    out = asyncio.run(search_tools.search_web("   "))
    assert "required" in out


def test_duckduckgo_failure_is_graceful(monkeypatch):
    monkeypatch.setattr(config.settings, "tavily_api_key", "")

    def boom(q, n):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(module, "_duckduckgo_sync", boom)
    out = asyncio.run(search_tools.search_web("anything", 3))
    assert "temporarily unavailable" in out

"""SearchTool - web search that works with zero API keys.

Order of preference:
1. Tavily (best quality)      - if TAVILY_API_KEY is set (free tier)
2. DuckDuckGo (no key at all) - always available fallback
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, max=4),
    retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
    reraise=True,
)
async def _tavily(payload: dict) -> dict:
    headers = {
        "Authorization": f"Bearer {settings.tavily_api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(TAVILY_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()


def _duckduckgo_sync(query: str, max_results: int) -> list[dict]:
    """Blocking DuckDuckGo lookup (runs in a worker thread)."""
    from ddgs import DDGS

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


class SearchTools:
    """Async web search with a free, keyless fallback."""

    async def search_web(self, query: str, max_results: int = 5) -> str:
        """Search the live web and return an answer plus source snippets.

        Args:
            query: What to look up, phrased as a natural-language question.
            max_results: How many sources to include (1-8).
        """
        query = (query or "").strip()
        if not query:
            return "Error: a search query is required."

        max_results = max(1, min(int(max_results), 8))
        if settings.tavily_api_key:
            return await self._search_tavily(query, max_results)
        return await self._search_duckduckgo(query, max_results)

    async def _search_tavily(self, query: str, max_results: int) -> str:
        try:
            data = await _tavily(
                {
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                    "include_answer": True,
                    "include_raw_content": False,
                }
            )
        except Exception as exc:  # fall back rather than fail the agent run
            logger.warning("Tavily failed (%s), falling back to DuckDuckGo", exc)
            return await self._search_duckduckgo(query, max_results)

        lines: list[str] = []
        answer = data.get("answer")
        if answer:
            lines.extend([f"Answer: {answer}", ""])
        for i, result in enumerate(data.get("results", []), start=1):
            lines.append(f"{i}. {result.get('title', 'Untitled')} - {result.get('url', '')}")
            snippet = (result.get("content") or "").strip().replace("\n", " ")
            if snippet:
                lines.append(f"   {snippet[:500]}")
        return "\n".join(lines) if lines else f"No results found for {query!r}."

    async def _search_duckduckgo(self, query: str, max_results: int) -> str:
        try:
            results = await asyncio.to_thread(_duckduckgo_sync, query, max_results)
        except ImportError:
            return (
                "Search is unavailable: install the free fallback with "
                "`uv pip install ddgs`, or set TAVILY_API_KEY."
            )
        except Exception as exc:
            logger.warning("DuckDuckGo search failed: %s", exc)
            return f"Search temporarily unavailable ({type(exc).__name__}). Try again shortly."

        if not results:
            return f"No results found for {query!r}."

        lines = ["Source: DuckDuckGo"]
        for i, result in enumerate(results, start=1):
            title = result.get("title", "Untitled")
            url = result.get("href") or result.get("url") or ""
            body = (result.get("body") or result.get("snippet") or "").strip().replace("\n", " ")
            lines.append(f"{i}. {title} - {url}")
            if body:
                lines.append(f"   {body[:400]}")
        return "\n".join(lines)


search_tools = SearchTools()

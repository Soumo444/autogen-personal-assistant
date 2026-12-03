"""Search fallback tests (no network)."""

from __future__ import annotations

import asyncio
import importlib

import pytest

from app import config

module = importlib.import_module("app.tools.search_tools")
from app.tools.search_tools import search_tools


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(config.settings, "tavily_api_key", "")
    module._reset_health()
    yield
    module._reset_health()


def _boom(query, max_results):
    raise RuntimeError("blocked by the provider")


def test_duckduckgo_when_it_works(monkeypatch):
    monkeypatch.setattr(module, "_stackoverflow_sync", _boom)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(module, "_google_news_sync", _boom)
    monkeypatch.setattr(module, "_hackernews_sync", _boom)
    monkeypatch.setattr(module, "_duckduckgo_html_sync", _boom)
    monkeypatch.setattr(
        module,
        "_duckduckgo_sync",
        lambda q, n: [
            {"title": "Python asyncio example", "href": "https://example.com", "body": "snippet"}
        ],
    )

    out = asyncio.run(search_tools.search_web("python asyncio", 3))
    assert "DuckDuckGo" in out
    assert "https://example.com" in out
    assert "snippet" in out


def test_falls_back_to_google_news_when_duckduckgo_fails(monkeypatch):
    monkeypatch.setattr(module, "_duckduckgo_sync", _boom)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(
        module,
        "_google_news_sync",
        lambda q, n: [
            {
                "title": "AI bubble deflating?",
                "url": "https://news.google.com/rss/articles/abc",
                "body": "Reuters · today",
            }
        ],
    )

    out = asyncio.run(search_tools.search_web("AI market bubble", 3))
    assert "Google News" in out
    assert "AI bubble deflating?" in out
    assert "https://news.google.com" in out


def test_hacker_news_is_used_before_wikipedia(monkeypatch):
    monkeypatch.setattr(module, "_duckduckgo_sync", _boom)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(module, "_google_news_sync", _boom)
    monkeypatch.setattr(
        module,
        "_hackernews_sync",
        lambda q, n: [{"title": "Show HN: thing", "url": "https://example.org/hn", "body": "Hacker News"}],
    )
    monkeypatch.setattr(module, "_wikipedia_sync", _boom)

    out = asyncio.run(search_tools.search_web("what is a cool project", 3))
    assert "Hacker News" in out
    assert "https://example.org/hn" in out


def test_stack_overflow_is_preferred_for_code_questions(monkeypatch):
    monkeypatch.setattr(module, "_duckduckgo_sync", _boom)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(module, "_google_news_sync", _boom)
    monkeypatch.setattr(
        module,
        "_stackoverflow_sync",
        lambda q, n: [{"title": "Why does asyncio do X?", "url": "https://stackoverflow.com/q/1", "body": "Stack Overflow"}],
    )
    monkeypatch.setattr(module, "_hackernews_sync", _boom)
    monkeypatch.setattr(module, "_wikipedia_sync", _boom)

    out = asyncio.run(search_tools.search_web("python asyncio task exception", 3))
    assert "Stack Overflow" in out
    assert "https://stackoverflow.com/q/1" in out


def test_empty_query_is_rejected():
    out = asyncio.run(search_tools.search_web("   "))
    assert "required" in out


def test_all_providers_failing_is_graceful(monkeypatch):
    for name in (
        "_duckduckgo_sync",
        "_jina_search_sync",
        "_google_news_sync",
        "_hackernews_sync",
        "_wikipedia_sync",
        "_stackoverflow_sync",
        "_duckduckgo_html_sync",
    ):
        monkeypatch.setattr(module, name, _boom)

    out = asyncio.run(search_tools.search_web("anything at all", 3))
    assert "temporarily unavailable" in out
    # The model must not be handed a raw exception for the user to read.
    assert "RuntimeError" not in out
    assert "DDGSException" not in out


def test_github_repo_url_is_recognised():
    assert module._github_target("tell me about github.com/Soumo444/autogen-personal-assistant") == (
        "Soumo444",
        "autogen-personal-assistant",
    )
    assert module._github_target("repos of https://github.com/Soumo444?tab=repositories") == (
        "Soumo444",
        "",
    )
    assert module._github_target("github.com/Soumo444/repo/issues") == ("Soumo444", "repo")
    assert module._github_target("latest ai news") is None


def test_github_metadata_is_used_first(monkeypatch):
    monkeypatch.setattr(
        module,
        "_github_sync",
        lambda q, n: [
            {
                "title": "Soumo444/autogen-personal-assistant — free AutoGen assistant",
                "url": "https://github.com/Soumo444/autogen-personal-assistant",
                "body": "GitHub · 0 stars · Python · updated 2026-12-02",
            }
        ],
    )
    for name in ("_duckduckgo_sync", "_jina_search_sync", "_google_news_sync", "_hackernews_sync", "_wikipedia_sync"):
        monkeypatch.setattr(module, name, _boom)

    out = asyncio.run(
        search_tools.search_web("what is github.com/Soumo444/autogen-personal-assistant", 3)
    )
    assert "GitHub" in out
    assert "autogen-personal-assistant" in out
    assert "Python" in out


def test_github_falls_back_to_mirror_when_rate_limited(monkeypatch):
    monkeypatch.setattr(module, "_github_api_rows", lambda owner, repo, n: None)
    monkeypatch.setattr(
        module,
        "_github_mirror_rows",
        lambda owner, repo, n: [
            {
                "title": "Soumo444/autogen-personal-assistant — Free multi-agent assistant",
                "url": "https://github.com/Soumo444/autogen-personal-assistant",
                "body": "GitHub · 1 stars · 0 forks · updated 2026-12-02",
            }
        ],
    )
    rows = module._github_sync("details of github.com/Soumo444/autogen-personal-assistant", 3)
    assert len(rows) == 1
    assert "1 stars" in rows[0]["body"]


def test_github_mirror_formats_repo_payload(monkeypatch):
    def fake_get(path):
        if path.startswith("/repos/"):
            return {
                "repo": {
                    "repo": "Soumo444/autogen-personal-assistant",
                    "description": "Free multi-agent assistant",
                    "stars": 1,
                    "forks": 0,
                    "pushedAt": "2026-12-02T17:10:08Z",
                }
            }
        return {"user": {"username": "Soumo444", "name": "Soumit"}, "repos": []}

    monkeypatch.setattr(module, "_http_get", lambda url, timeout=0, headers=None: __import__("json").dumps(fake_get(url.split(module.UNGH_API)[1])))
    rows = module._github_mirror_rows("Soumo444", "autogen-personal-assistant", 3)
    assert rows[0]["url"] == "https://github.com/Soumo444/autogen-personal-assistant"
    assert "1 stars" in rows[0]["body"]
    assert "2026-12-02" in rows[0]["body"]


def test_lookup_github_accepts_url_owner_repo_and_username(monkeypatch):
    calls = []

    def fake_api(owner, repo, n):
        calls.append((owner, repo))
        return [
            {
                "title": f"{owner}/{repo or 'repos'} — example",
                "url": f"https://github.com/{owner}/{repo}",
                "body": "GitHub · 1 stars",
            }
        ]

    monkeypatch.setattr(module, "_github_api_rows", fake_api)
    module._reset_health()

    for value, expected in [
        ("https://github.com/Soumo444/autogen-personal-assistant", ("Soumo444", "autogen-personal-assistant")),
        ("github.com/Soumo444", ("Soumo444", "")),
        ("Soumo444/autogen-personal-assistant.git", ("Soumo444", "autogen-personal-assistant")),
        ("@Soumo444", ("Soumo444", "")),
    ]:
        module._reset_health()
        out = asyncio.run(module.search_tools.lookup_github(value, 3))
        assert "Source: GitHub" in out
        assert calls[-1] == expected


def test_lookup_github_explains_missing_repo(monkeypatch):
    monkeypatch.setattr(module, "_github_api_rows", lambda owner, repo, n: None)
    monkeypatch.setattr(module, "_github_mirror_rows", lambda owner, repo, n: [])
    module._reset_health()
    out = asyncio.run(module.search_tools.lookup_github("Soumo444/does-not-exist", 3))
    assert "No public GitHub data" in out
    assert "private" in out


def test_query_routing_kinds():
    assert module._query_kind("why is the sky blue?") == "define"
    assert module._query_kind("what is quantum entanglement") == "define"
    assert module._query_kind("python asyncio error") == "tech"
    assert module._query_kind("latest news about Google Gemini") == "news"
    assert module._query_kind("AI market bubble") == "general"


def test_definition_question_skips_stack_overflow(monkeypatch):
    def _never(*_args, **_kwargs):
        raise AssertionError("Stack Overflow must not serve a 'why is' question")

    monkeypatch.setattr(module, "_duckduckgo_sync", _boom)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(module, "_stackoverflow_sync", _never)
    monkeypatch.setattr(
        module,
        "_wikipedia_sync",
        lambda q, n: [{"title": "Rayleigh scattering", "url": "https://en.wikipedia.org/wiki/Rayleigh_scattering", "body": "Why the sky is blue."}],
    )
    out = asyncio.run(search_tools.search_web("why is the sky blue?", 3))
    assert "Wikipedia" in out
    assert "Rayleigh scattering" in out


def test_results_are_cached(monkeypatch):
    calls = {"n": 0}

    def counting(query, max_results):
        calls["n"] += 1
        return [{"title": "Cached", "href": "https://example.net", "body": "body"}]

    monkeypatch.setattr(module, "_duckduckgo_sync", counting)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(module, "_google_news_sync", _boom)
    monkeypatch.setattr(module, "_hackernews_sync", _boom)
    monkeypatch.setattr(module, "_duckduckgo_html_sync", _boom)

    first = asyncio.run(search_tools.search_web("same query", 3))
    second = asyncio.run(search_tools.search_web("same query", 3))
    assert first == second
    assert calls["n"] == 1


def test_a_year_in_the_question_does_not_make_it_news():
    # "best free weather API ... 2026" used to be routed to Google News and
    # answered with unrelated AI headlines.
    assert module._query_kind("best free weather API for developers in 2026") == "general"
    assert module._query_kind("latest AI news 2026") == "news"


def test_unrelated_results_are_rejected():
    junk = [{"title": "API", "url": "https://en.wikipedia.org/wiki/API", "body": "weather report"}]
    assert module._relevant(junk, "best free weather api for developers", "general") is False

    good = [
        {
            "title": "10 Best Weather APIs for Developers in 2026 - Geekflare",
            "url": "https://geekflare.com/guides/weather-api/",
            "body": "free weather api comparison",
        }
    ]
    assert module._relevant(good, "best free weather api for developers", "general") is True

    # News headlines paraphrase the question, so any shared term is enough.
    headline = [{"title": "Bournemouth news: Brighton stalemate ends run", "url": "x", "body": "BBC"}]
    assert module._relevant(headline, "who won the Premier League match yesterday", "news") is True


def test_jina_reader_markdown_is_parsed(monkeypatch):
    markdown = """
Title: free weather api at DuckDuckGo

URL Source: https://lite.duckduckgo.com/lite/?q=free+weather+api

Markdown Content:
1.[10 Best Weather APIs - Geekflare](https://duckduckgo.com/l/?uddg=https%3A%2F%2Fgeekflare.com%2Fweather%2F&rut=abc)
10 **Best****Weather**APIs for developers building free weather dashboards.
geekflare.com/weather/

2.[Open-Meteo docs](https://open-meteo.com/en/docs)
No API key required for non-commercial free weather use, global coverage.
open-meteo.com/en/docs
"""
    monkeypatch.setattr(module, "_http_get", lambda *a, **k: markdown)

    rows = module._jina_search_sync("free weather api", 2)
    assert [row["title"] for row in rows] == ["10 Best Weather APIs - Geekflare", "Open-Meteo docs"]
    assert rows[0]["url"] == "https://geekflare.com/weather/"
    assert "free weather dashboards" in rows[0]["body"]
    assert "**" not in rows[0]["body"]
    # The bare domain line Jina adds is not used as the snippet.
    assert rows[1]["body"].startswith("No API key required")


def test_jina_reader_bot_challenge_is_reported(monkeypatch):
    monkeypatch.setattr(
        module,
        "_http_get",
        lambda *a, **k: "Unfortunately, bots use DuckDuckGo too. Please complete the following challenge.",
    )
    with pytest.raises(RuntimeError):
        module._jina_search_sync("anything", 2)


def test_brave_key_is_used_when_configured(monkeypatch):
    monkeypatch.setattr(config.settings, "brave_api_key", "test-key")
    monkeypatch.setattr(config.settings, "tavily_api_key", "")

    async def fake_brave(query, max_results):
        return [{"title": "Brave result", "url": "https://example.com/b", "body": "from Brave"}]

    monkeypatch.setattr(module, "_brave", fake_brave)
    out = asyncio.run(search_tools.search_web("some query", 3))
    assert "Source: Brave" in out
    assert "https://example.com/b" in out


def test_a_failing_keyed_provider_falls_back_to_the_free_chain(monkeypatch):
    monkeypatch.setattr(config.settings, "brave_api_key", "test-key")

    async def broken(query, max_results):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(module, "_brave", broken)
    monkeypatch.setattr(
        module,
        "_duckduckgo_sync",
        lambda q, n: [{"title": "Free result", "url": "https://example.com/f", "body": "free search"}],
    )
    out = asyncio.run(search_tools.search_web("free result query", 3))
    assert "https://example.com/f" in out


def test_bing_news_rss_is_parsed_and_unwrapped(monkeypatch):
    rss = """<?xml version="1.0" encoding="utf-8"?><rss><channel>
    <item>
      <title>Arsenal 2-2 Manchester City</title>
      <link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;url=https%3a%2f%2fexample.com%2freport&amp;c=1</link>
      <pubDate>Thu, 03 Dec 2026 20:00:00 GMT</pubDate>
      <description>Match report and highlights.</description>
    </item>
    </channel></rss>"""
    seen = {}

    def fake_get(url, *args, **kwargs):
        seen["url"] = url
        return rss

    monkeypatch.setattr(module, "_http_get", fake_get)
    rows = module._bing_news_sync("Premier League match report", 2)
    assert rows[0]["url"] == "https://example.com/report"
    assert "Arsenal 2-2 Manchester City" in rows[0]["title"]
    assert "Match report" in rows[0]["body"]
    # A football question is narrowed so Bing does not return another sport.
    assert "football+results" in seen["url"] or "football%20results" in seen["url"]


def test_bing_news_covers_for_google_news(monkeypatch):
    monkeypatch.setattr(module, "_duckduckgo_sync", _boom)
    monkeypatch.setattr(module, "_jina_search_sync", _boom)
    monkeypatch.setattr(module, "_google_news_sync", _boom)
    monkeypatch.setattr(
        module,
        "_bing_news_sync",
        lambda q, n: [
            {
                "title": "English Premier League: Who Won Yesterday's Arsenal Vs Chelsea Match?",
                "url": "https://example.com/premier-league",
                "body": "Bing News · today",
            }
        ],
    )

    out = asyncio.run(search_tools.search_web("who won the Premier League match yesterday", 3))
    assert "Bing News" in out
    assert "https://example.com/premier-league" in out


def test_bold_fragments_are_cleaned_without_gluing_words():
    messy = "10 **Best****Weather**APIs for **developer**-focused reviews , from Open-Meteo."
    assert module._tidy_snippet(messy) == "10 Best Weather APIs for developer-focused reviews, from Open-Meteo."

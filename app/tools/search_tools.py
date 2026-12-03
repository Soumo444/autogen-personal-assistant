"""SearchTool - web search that works with zero API keys.

Free providers are tried in order until one returns results:

1. Tavily                    - if ``TAVILY_API_KEY`` is set (free tier)
2. ddgs (multi-backend)      - DuckDuckGo/Bing/Brave/Mojeek rotation
3. Google News RSS           - keyless and reachable from datacenter IPs
4. Hacker News (Algolia)     - keyless, good for tech and news discussion
5. Stack Overflow            - keyless, for programming questions
6. Wikipedia search API      - encyclopedic facts
7. DuckDuckGo HTML endpoint  - last resort (often bot-challenged)

DuckDuckGo throttles (or blocks) cloud IPs, which produced
``DDGSException: Search temporarily unavailable`` on hosted deployments.
A failing provider is now skipped for a while instead of being retried on
every request, and the next provider answers instead of the whole tool failing.
"""

from __future__ import annotations

import asyncio
import html as html_lib
import logging
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings

logger = logging.getLogger(__name__)

# ddgs/primp log every backend probe at INFO, which drowns the app log.
for _noisy in ("ddgs", "primp"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

TAVILY_URL = "https://api.tavily.com/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
SERPER_URL = "https://google.serper.dev/search"
NEWS_URL = "https://news.google.com/rss/search"
BING_NEWS_URL = "https://www.bing.com/news/search"
DDG_HTML_URL = "https://html.duckduckgo.com/html/"
JINA_LITE_URL = "https://r.jina.ai/https://lite.duckduckgo.com/lite/?q="
WIKI_URL = "https://en.wikipedia.org/w/api.php"
HN_URL = "https://hn.algolia.com/api/v1/search"
SO_URL = "https://api.stackexchange.com/2.3/search/advanced"
GITHUB_API = "https://api.github.com"
UNGH_API = "https://ungh.cc"

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
_WIKI_UA = (
    "AutoGenPersonalAssistant/1.1 (personal project; "
    "https://github.com/Soumo444/autogen-personal-assistant)"
)

_PROVIDER_TIMEOUT = 10.0
_FAILURE_COOLDOWN = 600.0  # skip a provider for 10 minutes after it fails
_CACHE_TTL = 300.0

# query -> (expires_at, formatted answer)
_CACHE: dict[str, tuple[float, str]] = {}
# provider -> epoch seconds until which it should be skipped
_DOWN_UNTIL: dict[str, float] = {}


def _is_down(name: str) -> bool:
    return _DOWN_UNTIL.get(name, 0.0) > time.time()


def _mark_down(name: str) -> None:
    _DOWN_UNTIL[name] = time.time() + _FAILURE_COOLDOWN


def _reset_health() -> None:
    """Used by tests (and after a manual settings change)."""
    _DOWN_UNTIL.clear()
    _CACHE.clear()


def _http_get(url: str, timeout: float = _PROVIDER_TIMEOUT, headers: dict | None = None) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": _BROWSER_UA, **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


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


async def _brave(query: str, max_results: int) -> list[dict]:
    """Brave Search API - free tier 2,000 queries/month, no card."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.get(
            BRAVE_URL,
            params={"q": query, "count": max_results},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": settings.brave_api_key,
            },
        )
        response.raise_for_status()
        data = response.json()
    return [
        {"title": item.get("title"), "url": item.get("url"), "body": item.get("description")}
        for item in ((data.get("web") or {}).get("results") or [])[:max_results]
    ]


async def _serper(query: str, max_results: int) -> list[dict]:
    """Serper.dev Google results - free starter credits, no card."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            SERPER_URL,
            json={"q": query, "num": max_results},
            headers={"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"},
        )
        response.raise_for_status()
        data = response.json()
    return [
        {"title": item.get("title"), "url": item.get("link"), "body": item.get("snippet")}
        for item in (data.get("organic") or [])[:max_results]
    ]


# --------------------------------------------------------------------------- #
#  Keyless providers (blocking, run in a worker thread)
# --------------------------------------------------------------------------- #
def _duckduckgo_sync(query: str, max_results: int) -> list[dict]:
    """ddgs lookup with backend rotation (runs in a worker thread).

    DuckDuckGo itself blocks many cloud IPs, which is why the hosted app
    returned "search unavailable". The Bing and Yahoo backends bundled with
    ``ddgs`` use different endpoints and keep working, so they are tried first.
    """
    from ddgs import DDGS

    last_error: Exception | None = None
    # The ddgs package exposes brave, duckduckgo, grokipedia, mojeek, startpage,
    # wikipedia and yahoo. "auto" tries all of them (10-13 s); yahoo and mojeek
    # answer in 1-2 s and are not blocked from cloud IPs, so try them first.
    for backend in ("yahoo", "mojeek", "startpage", "auto", "html"):
        try:
            with DDGS(timeout=7) as ddgs:
                rows = list(ddgs.text(query, max_results=max_results, backend=backend))
            if rows:
                return rows
        except Exception as exc:  # try the next backend
            last_error = exc
    if last_error is not None:
        raise last_error
    return []


def _google_news_sync(query: str, max_results: int) -> list[dict]:
    """Google News RSS - keyless, fast and allowed from cloud hosts."""
    params = urllib.parse.urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    )
    root = ET.fromstring(_http_get(f"{NEWS_URL}?{params}"))
    results: list[dict] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not link:
            continue
        published = (item.findtext("pubDate") or "").strip()
        source = (item.findtext("source") or "").strip()
        if source and title.endswith(f" - {source}"):
            title = title[: -(len(source) + 3)]
        body = " · ".join(part for part in (source, published) if part)
        results.append({"title": title or "Untitled", "url": link, "body": body})
        if len(results) >= max_results:
            break
    return results


def _bing_news_sync(query: str, max_results: int) -> list[dict]:
    """Bing News RSS - keyless, fast, and usually reachable from cloud hosts.

    Google News blocks some datacenter IPs, so this is the second news source.
    A sports question is expanded with "results" so Bing does not return an
    unrelated match from another sport.
    """
    lowered = query.lower()
    if any(word in lowered for word in ("premier league", "football", "soccer", "champions league")):
        query = f"{query} football results"
    elif any(word in lowered for word in ("cricket", "ipl", "test match")):
        query = f"{query} cricket results"

    params = urllib.parse.urlencode({"q": query, "format": "rss"})
    root = ET.fromstring(_http_get(f"{BING_NEWS_URL}?{params}"))

    results: list[dict] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not title or not link:
            continue
        published = (item.findtext("pubDate") or "").strip()
        description = _clean(item.findtext("description") or "")
        body = " · ".join(part for part in ("Bing News", published, description[:220]) if part)
        results.append({"title": title, "url": _unwrap_bing(link), "body": body})
        if len(results) >= max_results:
            break
    return results


def _unwrap_bing(link: str) -> str:
    """Bing RSS wraps publisher links in an apiclick redirect; unwrap it."""
    if "bing.com" not in link or "apiclick" not in link:
        return link
    real = urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get("url")
    return real[0] if real else link


def _duckduckgo_html_sync(query: str, max_results: int) -> list[dict]:
    """Scrape the no-JavaScript DuckDuckGo result page."""
    body = urllib.parse.urlencode({"q": query, "kl": "us-en"}).encode()
    request = urllib.request.Request(
        DDG_HTML_URL,
        data=body,
        headers={
            "User-Agent": _BROWSER_UA,
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(request, timeout=_PROVIDER_TIMEOUT) as response:
        page = response.read().decode("utf-8", "replace")

    if "result__a" not in page:
        raise RuntimeError("DuckDuckGo returned no results markup (blocked or empty)")

    titles = re.findall(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S
    )
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', page, re.S)
    results: list[dict] = []
    for index, (href, title) in enumerate(titles[:max_results]):
        url = html_lib.unescape(href)
        if "uddg=" in url:
            url = urllib.parse.unquote(
                urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("uddg", [url])[0]
            )
        if url.startswith("//"):
            url = "https:" + url
        snippet = _clean(snippets[index]) if index < len(snippets) else ""
        results.append({"title": _clean(title) or "Untitled", "url": url, "body": snippet})
    return results


def _tidy_snippet(text: str) -> str:
    """Drop markdown emphasis that DuckDuckGo sprinkles inside words.

    DuckDuckGo bolds every matched fragment (``**free****weather****API**``), so
    removing the markers alone glues words together and replacing them with a
    space leaves gaps before punctuation.
    """
    cleaned = re.sub(r"\s+", " ", text.replace("**", " ")).strip()
    cleaned = re.sub(r"\s+([,.;:!?)\]])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[])\s+", r"\1", cleaned)
    cleaned = re.sub(r"\s+-", "-", cleaned)
    return cleaned


def _jina_search_sync(query: str, max_results: int) -> list[dict]:
    """DuckDuckGo lite fetched through Jina Reader (keyless, different egress IP).

    DuckDuckGo blocks cloud IPs directly, and r.jina.ai answers HTTP 422 for the
    old ``/html/`` endpoint, but the ``lite`` endpoint renders as a numbered
    markdown list in about half a second. That makes this the fastest general
    web index available to a hosted deployment with no API key.
    """
    raw = _http_get(
        JINA_LITE_URL + urllib.parse.quote(query),
        timeout=15,
        headers={"Accept": "text/plain"},
    )
    lowered = raw.lower()
    if "anomaly" in lowered or "bots use duckduckgo" in lowered or "captcha" in lowered:
        raise RuntimeError("DuckDuckGo served a bot challenge through the reader")

    if "Markdown Content:" in raw:
        raw = raw.split("Markdown Content:", 1)[1]

    # Lite renders "1.[Title](url)" followed by a snippet and a bare domain.
    matches = list(
        re.compile(r"^\s*\d+\.\s*\[(.+?)\]\((https?://[^)\s]+)\)\s*$", re.M).finditer(raw)
    )
    results: list[dict] = []
    for index, match in enumerate(matches[:max_results]):
        title = _clean(match.group(1))
        link = html_lib.unescape(match.group(2))
        if "uddg=" in link:
            link = urllib.parse.unquote(
                urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get("uddg", [link])[0]
            )
        tail_end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        tail = raw[match.end() : tail_end]
        body = ""
        for line in tail.splitlines():
            candidate = _clean(line)
            # Skip the bare "example.com/path" line Jina adds under each result.
            if len(candidate) >= 30 and " " in candidate:
                body = _tidy_snippet(candidate)
                break
        results.append({"title": title or "Untitled", "url": link, "body": body})
    return results


def _hackernews_sync(query: str, max_results: int) -> list[dict]:
    """Hacker News search (Algolia) - keyless and reliable from cloud hosts."""
    params = urllib.parse.urlencode(
        {"query": query, "hitsPerPage": max(1, min(max_results, 8)), "tags": "(story,comment)"}
    )
    import json as _json

    raw = _http_get(f"{HN_URL}?{params}")
    results: list[dict] = []
    for hit in _json.loads(raw).get("hits") or []:
        title = (hit.get("title") or hit.get("story_title") or "").strip()
        if not title:
            continue
        link = hit.get("url") or hit.get("story_url")
        if not link:
            link = f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
        points = hit.get("points")
        comments = hit.get("num_comments")
        meta = " · ".join(
            part
            for part in (
                "Hacker News",
                f"{points} points" if points else "",
                f"{comments} comments" if comments else "",
            )
            if part
        )
        results.append({"title": title, "url": link, "body": meta})
    return results


_TECH_WORDS = (
    "python", "javascript", "typescript", "java", "golang", "rust", "react", "node",
    "asyncio", "docker", "kubernetes", "sql", "error", "exception",
    "traceback", "stack", "git", "linux", "windows", "pip", "npm", "css", "html",
    "fastapi", "django", "flask", "autogen",
)

_CODE_PHRASES = (
    "not working", "doesn't work", "does not work", "how to fix",
    "install ", "compile", "syntax", "stack trace", "unit test", "code ",
)

_DEFINITIONAL = (
    "what is", "what are", "what was", "why is", "why are", "why do", "how does",
    "who is", "who was", "explain ", "meaning of", "definition of", "tell me about",
    "difference between",
)

_NEWSY = (
    "news", "latest", "today", "tonight", "current", "price", "stock", "score",
    "who won", "release date", "announced", "launch", "update",
)


def _looks_technical(query: str) -> bool:
    lowered = query.lower()
    if any(word in lowered for word in _TECH_WORDS):
        return True
    return any(phrase in lowered for phrase in _CODE_PHRASES)


def _query_kind(query: str) -> str:
    """Route a question to the provider chain most likely to answer it well."""
    lowered = query.lower()
    if _looks_technical(query):
        return "tech"
    if any(phrase in lowered for phrase in _NEWSY):
        return "news"
    if any(phrase in lowered for phrase in _DEFINITIONAL):
        return "define"
    return "general"


_STOPWORDS = frozenset(
    """a an and are as at be best by can could do does for from get give has have how
    i in is it its me my of on or please show tell than that the their them then there
    these this to was we were what when where which who why will with would you your
    about into like more most new now some such just also very""".split()
)


def _terms(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]{4,}", (text or "").lower())
        if word not in _STOPWORDS
    }


def _relevant(rows: list[dict], query: str, kind: str = "general") -> bool:
    """Reject a result set that shares almost nothing with the question.

    A blocked search backend sometimes returns generic pages ("Best - Wikipedia")
    instead of an error. Treating that as success is worse than trying the next
    provider, because the model then has to excuse unrelated sources.
    """
    want = _terms(query)
    if not want:
        return True
    if kind in ("news", "define"):
        # Google News and Wikipedia search are already query-targeted; their
        # wording often differs from the question ("Rayleigh scattering" for
        # "why is the sky blue"), so a word check would reject good answers.
        return bool(rows)
    for row in rows[:5]:
        title = _terms(str(row.get("title") or ""))
        body = _terms(str(row.get("body") or ""))
        # A generic page such as Wikipedia's "API" article matches one word by
        # accident; require a real title match plus a second term overall.
        need = 1 if len(want) <= 2 else 2
        if (want & title) and len(want & (title | body)) >= need:
            return True
    return False


def _stackoverflow_sync(query: str, max_results: int) -> list[dict]:
    """Stack Overflow search API - keyless and reliable from cloud hosts."""
    params = urllib.parse.urlencode(
        {
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "site": "stackoverflow",
            "pagesize": max(1, min(max_results, 8)),
            "filter": "withbody",
        }
    )
    import json as _json

    raw = _http_get(f"{SO_URL}?{params}", headers={"Accept-Encoding": "identity"})
    results: list[dict] = []
    for item in _json.loads(raw).get("items") or []:
        title = (item.get("title") or "").strip()
        if not title:
            continue
        score = item.get("score")
        answered = item.get("is_answered")
        meta = " · ".join(
            part
            for part in (
                "Stack Overflow",
                f"score {score}" if score is not None else "",
                "answered" if answered else "unanswered",
            )
            if part
        )
        results.append(
            {
                "title": _clean(title),
                "url": item.get("link") or "",
                "body": meta + " — " + _clean(item.get("body") or "")[:300],
            }
        )
    return results


def _github_target(query: str) -> tuple[str, str] | None:
    """Return ``(owner, repo)`` when the question names a GitHub repository."""
    match = re.search(r"github\.com/([A-Za-z0-9-]{1,39})(?:/([A-Za-z0-9._-]+))?", query, re.I)
    if not match:
        return None
    owner, repo = match.group(1), (match.group(2) or "").rstrip(".")
    if repo.lower() in {"", "issues", "pulls", "actions", "tree", "blob"}:
        repo = ""
    return owner, repo


def _github_join(*parts: object) -> str:
    return " · ".join(str(p) for p in parts if p)


def _github_api_rows(owner: str, repo: str, max_results: int) -> list[dict] | None:
    """Full metadata from api.github.com, or ``None`` when rate-limited/blocked."""
    import json as _json
    import urllib.error

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AutoGenPersonalAssistant/1.1",
    }

    def _get(path: str) -> object:
        return _json.loads(_http_get(GITHUB_API + path, headers=headers))

    try:
        if repo:
            data = _get(f"/repos/{owner}/{repo}")
            return [
                {
                    "title": f"{data.get('full_name') or owner + '/' + repo} — {data.get('description') or 'no description'}",
                    "url": data.get("html_url") or f"https://github.com/{owner}/{repo}",
                    "body": _github_join(
                        "GitHub",
                        f"{data.get('stargazers_count', 0)} stars",
                        f"{data.get('forks_count', 0)} forks",
                        data.get("language") or "",
                        f"updated {str(data.get('pushed_at') or '')[:10]}",
                        ", ".join(data.get("topics") or []),
                    ),
                }
            ]

        profile = _get(f"/users/{owner}")
        rows = [
            {
                "title": f"{profile.get('name') or owner} (@{owner}) — {profile.get('bio') or 'GitHub profile'}",
                "url": profile.get("html_url") or f"https://github.com/{owner}",
                "body": _github_join(
                    "GitHub",
                    f"{profile.get('public_repos', 0)} public repos",
                    f"{profile.get('followers', 0)} followers",
                ),
            }
        ]
        repos = _get(f"/users/{owner}/repos?sort=updated&per_page={max(1, min(max_results, 8))}")
        for item in repos if isinstance(repos, list) else []:
            rows.append(
                {
                    "title": f"{item.get('name')} — {item.get('description') or 'no description'}",
                    "url": item.get("html_url") or "",
                    "body": _github_join(
                        "GitHub",
                        item.get("language") or "",
                        f"{item.get('stargazers_count', 0)} stars",
                        f"updated {str(item.get('pushed_at') or '')[:10]}",
                    ),
                }
            )
        return rows
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError) as exc:
        code = getattr(exc, "code", "network")
        logger.info("GitHub API unavailable (%s) for %s/%s; using mirror", code, owner, repo)
        return None


def _github_mirror_rows(owner: str, repo: str, max_results: int) -> list[dict]:
    """Keyless GitHub mirror (ungh.cc) for hosts whose shared IP is rate-limited.

    The mirror has no language/topics fields, so those are simply omitted
    instead of being invented.
    """
    import json as _json
    import urllib.error

    def _get(path: str) -> dict:
        return _json.loads(_http_get(UNGH_API + path, headers={"Accept": "application/json"}))

    try:
        if repo:
            data = _get(f"/repos/{owner}/{repo}").get("repo") or {}
            return [
                {
                    "title": f"{data.get('repo') or owner + '/' + repo} — {data.get('description') or 'no description'}",
                    "url": f"https://github.com/{data.get('repo') or owner + '/' + repo}",
                    "body": _github_join(
                        "GitHub",
                        f"{data.get('stars', 0)} stars",
                        f"{data.get('forks', 0)} forks",
                        f"updated {str(data.get('pushedAt') or '')[:10]}",
                    ),
                }
            ]

        user = _get(f"/users/{owner}").get("user") or {}
        repos = (_get(f"/users/{owner}/repos").get("repos") or [])[: max(1, min(max_results, 8))]
        rows = [
            {
                "title": f"{user.get('name') or owner} (@{user.get('username') or owner}) — GitHub profile",
                "url": f"https://github.com/{user.get('username') or owner}",
                "body": _github_join("GitHub", "public repositories"),
            }
        ]
        for item in repos:
            rows.append(
                {
                    "title": f"{item.get('name')} — {item.get('description') or 'no description'}",
                    "url": f"https://github.com/{item.get('repo') or owner + '/' + item.get('name')}",
                    "body": _github_join(
                        "GitHub",
                        f"{item.get('stars', 0)} stars",
                        f"updated {str(item.get('pushedAt') or '')[:10]}",
                    ),
                }
            )
        return rows
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError) as exc:
        logger.info("GitHub mirror unavailable (%s) for %s/%s", getattr(exc, "code", "network"), owner, repo)
        return []


def _github_sync(query: str, max_results: int) -> list[dict]:
    """Real repository metadata with no API key.

    api.github.com allows 60 requests/hour per IP, which cloud hosts share and
    exhaust quickly, so a ``None`` result falls back to a keyless mirror.
    """
    target = _github_target(query)
    if not target:
        return []
    owner, repo = target
    rows = _github_api_rows(owner, repo, max_results)
    if rows is None:
        rows = _github_mirror_rows(owner, repo, max_results)
    return rows[:max_results]


def _wikipedia_sync(query: str, max_results: int) -> list[dict]:
    """Wikipedia search - encyclopedic fallback that cloud hosts can reach."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max(1, min(max_results, 8)),
            "format": "json",
            "utf8": "1",
        }
    )
    raw = _http_get(f"{WIKI_URL}?{params}", headers={"User-Agent": _WIKI_UA})
    import json as _json

    hits = (_json.loads(raw).get("query") or {}).get("search") or []
    results: list[dict] = []
    for hit in hits:
        title = (hit.get("title") or "").strip()
        if not title:
            continue
        results.append(
            {
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                "body": _clean(hit.get("snippet") or ""),
            }
        )
    return results


def _format(results: list[dict], source: str) -> str:
    lines = [f"Source: {source}"]
    for i, result in enumerate(results, start=1):
        title = result.get("title") or "Untitled"
        url = result.get("href") or result.get("url") or ""
        body = (result.get("body") or result.get("snippet") or "").strip().replace("\n", " ")
        if title.lower().startswith("no results"):
            continue
        lines.append(f"{i}. {title} - {url}")
        if body:
            lines.append(f"   {body[:400]}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _cache_key(query: str, max_results: int) -> str:
    return f"{max_results}:{query.strip().lower()}"


class SearchTools:
    """Async web search with several free, keyless fallbacks."""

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

        key = _cache_key(query, max_results)
        cached = _CACHE.get(key)
        if cached and cached[0] > time.time():
            return cached[1]

        if settings.tavily_api_key:
            answer = await self._search_tavily(query, max_results)
        elif settings.brave_api_key:
            answer = await self._search_keyed("Brave", _brave, query, max_results)
        elif settings.serper_api_key:
            answer = await self._search_keyed("Serper", _serper, query, max_results)
        else:
            answer = await self._search_free(query, max_results)

        if answer:
            _CACHE[key] = (time.time() + _CACHE_TTL, answer)
            if len(_CACHE) > 64:
                for stale in [k for k, v in _CACHE.items() if v[0] <= time.time()]:
                    _CACHE.pop(stale, None)
        return answer or self._unavailable(query)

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
            logger.warning("Tavily failed (%s); using the keyless fallbacks", exc)
            return await self._search_free(query, max_results)

        lines: list[str] = []
        answer = data.get("answer")
        if answer:
            lines.extend([f"Answer: {answer}", ""])
        for i, result in enumerate(data.get("results", []), start=1):
            lines.append(f"{i}. {result.get('title', 'Untitled')} - {result.get('url', '')}")
            snippet = (result.get("content") or "").strip().replace("\n", " ")
            if snippet:
                lines.append(f"   {snippet[:500]}")
        return "\n".join(lines) if lines else ""

    async def _search_keyed(self, label: str, func, query: str, max_results: int) -> str:
        """Use a free-tier API key when present; fall back to the keyless chain."""
        try:
            rows = await func(query, max_results)
        except Exception as exc:  # noqa: BLE001 - never fail the whole request
            logger.warning("%s search failed (%s); using the keyless fallbacks", label, exc)
            return await self._search_free(query, max_results)
        return _format(rows, label) or await self._search_free(query, max_results)

    async def _search_free(self, query: str, max_results: int) -> str:
        """Try the keyless providers in order; return the first useful answer."""
        providers = []
        if _github_target(query):
            providers.append(("GitHub", "github", _github_sync, _PROVIDER_TIMEOUT))

        ddg = ("DuckDuckGo", "ddg", _duckduckgo_sync, 8.0)
        jina = ("DuckDuckGo (reader)", "jina", _jina_search_sync, 15.0)
        news = ("Google News", "news", _google_news_sync, _PROVIDER_TIMEOUT)
        bing_news = ("Bing News", "bing-news", _bing_news_sync, _PROVIDER_TIMEOUT)
        stackoverflow = ("Stack Overflow", "stackoverflow", _stackoverflow_sync, _PROVIDER_TIMEOUT)
        wikipedia = ("Wikipedia", "wikipedia", _wikipedia_sync, _PROVIDER_TIMEOUT)
        hackernews = ("Hacker News", "hackernews", _hackernews_sync, _PROVIDER_TIMEOUT)
        ddg_html = ("DuckDuckGo (HTML)", "ddg-html", _duckduckgo_html_sync, _PROVIDER_TIMEOUT)

        kind = _query_kind(query)
        if kind == "news":
            # Google News RSS is keyless; Bing News is the same idea from a
            # different network. Both beat the general index for dated questions.
            providers.extend([news, bing_news, jina, ddg, hackernews, ddg_html])
        elif kind == "tech":
            providers.extend([stackoverflow, jina, ddg, hackernews, news, bing_news, ddg_html])
        elif kind == "define":
            # Encyclopedic questions are the one case where Wikipedia is right.
            providers.extend([jina, ddg, wikipedia, news, bing_news, hackernews, ddg_html])
        else:
            providers.extend([jina, ddg, news, bing_news, hackernews, ddg_html])

        fallback = ""
        started = time.monotonic()
        for label, key, func, budget in providers:
            if _is_down(key):
                continue
            if time.monotonic() - started > 35:
                logger.info("Search budget exhausted; using the best answer so far")
                break
            try:
                rows = await asyncio.wait_for(
                    asyncio.to_thread(func, query, max_results), timeout=budget
                )
            except asyncio.TimeoutError:
                logger.warning("%s search timed out", label)
                _mark_down(key)
                continue
            except ImportError:
                logger.warning("ddgs is not installed; skipping DuckDuckGo")
                _mark_down(key)
                continue
            except Exception as exc:
                logger.warning("%s search failed: %s: %s", label, type(exc).__name__, exc)
                _mark_down(key)
                continue
            answer = _format(rows or [], label)
            if not answer:
                continue
            if _relevant(rows or [], query, kind):
                return answer
            logger.info("%s returned unrelated results; trying the next provider", label)
            fallback = fallback or answer
        return fallback

    async def lookup_github(self, account: str, max_results: int = 5) -> str:
        """Look up a GitHub user or repository and return real metadata.

        Use this instead of a general web search whenever the user asks about a
        GitHub repository, profile, stars, forks or "what repos do I have".

        Args:
            account: A GitHub URL, "owner/repo", or a username such as Soumo444.
            max_results: How many repositories to include (1-8).
        """
        raw = (account or "").strip()
        if not raw:
            return "Error: a GitHub username, repository or URL is required."

        max_results = max(1, min(int(max_results), 8))
        cleaned = re.sub(r"^https?://", "", raw, flags=re.I)
        cleaned = re.sub(r"^(www\.)?github\.com/", "", cleaned, flags=re.I)
        cleaned = cleaned.split("?", 1)[0].split("#", 1)[0].strip("/").lstrip("@")
        cleaned = re.sub(r"\.git$", "", cleaned, flags=re.I)

        parts = [p for p in cleaned.split("/") if p]
        if not parts:
            return "Error: a GitHub username, repository or URL is required."
        owner = parts[0]
        repo = re.sub(r"[^A-Za-z0-9._-]", "", parts[1]) if len(parts) > 1 else ""

        key = f"github:{owner.lower()}/{repo.lower()}:{max_results}"
        cached = _CACHE.get(key)
        if cached and cached[0] > time.time():
            return cached[1]

        rows = await asyncio.to_thread(_github_api_rows, owner, repo, max_results)
        if rows is None:
            rows = await asyncio.to_thread(_github_mirror_rows, owner, repo, max_results)
        answer = _format(rows, "GitHub")
        if not answer:
            return (
                f"No public GitHub data found for {owner}{'/' + repo if repo else ''}. "
                "Ask the user to check the spelling, or the repository may be private."
            )
        _CACHE[key] = (time.time() + _CACHE_TTL, answer)
        return answer

    def _unavailable(self, query: str) -> str:
        return (
            "Web search is temporarily unavailable from this server. "
            "Tell the user you could not reach live sources and that they can retry in a "
            "minute; do not mention exception names or stack traces."
        )


search_tools = SearchTools()

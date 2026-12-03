"""TEMPORARY: probe search providers from the deployed host's own network.

Delete this module and the /probe-search route once the working providers are
known. Nothing here is imported by the app at runtime.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import urllib.parse
import urllib.request

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _get(url: str, timeout: float = 15.0, headers: dict | None = None, data: bytes | None = None) -> str:
    merged = {"User-Agent": _UA, "Accept-Language": "en-US,en;q=0.9"}
    if headers:
        merged.update(headers)
    request = urllib.request.Request(url, headers=merged, data=data)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


LAST: dict[str, str] = {}


def _record(name: str, body: str) -> None:
    LAST[name] = body[:20000]


def _strip(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html_lib.unescape(value or ""))).strip()


def mojeek(query: str, n: int) -> list[dict]:
    body = _get("https://www.mojeek.com/search?" + urllib.parse.urlencode({"q": query}))
    _record("mojeek", body)
    rows = []
    for match in re.finditer(
        r'<a class="ob"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?<p class="s">(.*?)</p>',
        body,
        re.S,
    ):
        rows.append({"title": _strip(match.group(2)), "url": match.group(1), "body": _strip(match.group(3))})
        if len(rows) >= n:
            break
    if not rows:
        for match in re.finditer(r'<h2><a href="(https?://[^"]+)"[^>]*>(.*?)</a></h2>', body, re.S):
            rows.append({"title": _strip(match.group(2)), "url": match.group(1), "body": ""})
            if len(rows) >= n:
                break
    return rows


def lite_ddg(query: str, n: int) -> list[dict]:
    data = urllib.parse.urlencode({"q": query, "kl": "us-en"}).encode()
    body = _get(
        "https://lite.duckduckgo.com/lite/",
        headers={"Content-Type": "application/x-www-form-urlencoded", "Referer": "https://lite.duckduckgo.com/"},
        data=data,
    )
    if "anomaly" in body.lower() or "bots use duckduckgo" in body.lower():
        raise RuntimeError("bot challenge")
    rows = []
    for match in re.finditer(
        r'<a[^>]+class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?<td class="result-snippet">(.*?)</td>',
        body,
        re.S,
    ):
        link = html_lib.unescape(match.group(1))
        if "uddg=" in link:
            link = urllib.parse.unquote(
                urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get("uddg", [link])[0]
            )
        rows.append({"title": _strip(match.group(2)), "url": link, "body": _strip(match.group(3))})
        if len(rows) >= n:
            break
    return rows


def bing_html(query: str, n: int) -> list[dict]:
    body = _get("https://www.bing.com/search?" + urllib.parse.urlencode({"q": query, "setlang": "en"}))
    _record("bing_html", body)
    if "captcha" in body.lower() and "challenge" in body.lower():
        raise RuntimeError("bot challenge")
    rows = []
    for match in re.finditer(r'<li class="b_algo".*?<h2><a href="([^"]+)"[^>]*>(.*?)</a></h2>.*?(?:<p[^>]*>(.*?)</p>)?', body, re.S):
        rows.append({"title": _strip(match.group(2)), "url": match.group(1), "body": _strip(match.group(3) or "")})
        if len(rows) >= n:
            break
    return rows


def searx(query: str, n: int) -> list[dict]:
    errors = []
    for instance in (
        "https://searx.be",
        "https://search.inetol.net",
        "https://priv.au",
        "https://searxng.site",
        "https://opnxng.com",
    ):
        try:
            body = _get(
                instance + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"}),
                headers={"Accept": "application/json"},
                timeout=12,
            )
            data = json.loads(body)
            rows = [
                {"title": r.get("title", ""), "url": r.get("url", ""), "body": r.get("content", "")}
                for r in (data.get("results") or [])[:n]
            ]
            if rows:
                return rows
            errors.append(instance + ": empty")
        except Exception as exc:
            errors.append(f"{instance}: {type(exc).__name__} {str(exc)[:40]}")
    raise RuntimeError("; ".join(errors)[:200])


def qwant(query: str, n: int) -> list[dict]:
    params = urllib.parse.urlencode(
        {"q": query, "count": n, "locale": "en_US", "offset": 0, "device": "desktop", "safesearch": 1}
    )
    body = _get("https://api.qwant.com/v3/search/web?" + params, headers={"Accept": "application/json"})
    data = json.loads(body)
    items = (((data.get("data") or {}).get("result") or {}).get("items")) or []
    return [
        {
            "title": (it.get("title") or ""),
            "url": (it.get("url") or ""),
            "body": (it.get("desc") or ""),
        }
        for it in items[:n]
    ]


def marginalia(query: str, n: int) -> list[dict]:
    body = _get("https://search.marginalia.nu/search?" + urllib.parse.urlencode({"query": query}))
    _record("marginalia", body)
    rows = []
    for match in re.finditer(r'<a[^>]+href="(https?://[^"]+)"[^>]*class="[^"]*title[^"]*"[^>]*>(.*?)</a>', body, re.S):
        rows.append({"title": _strip(match.group(2)), "url": match.group(1), "body": ""})
        if len(rows) >= n:
            break
    return rows


def jina_plain(query: str, n: int) -> list[dict]:
    body = _get(
        "https://r.jina.ai/https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query),
        headers={"Accept": "text/plain"},
        timeout=20,
    )
    _record("jina_plain", body)
    rows = []
    for match in re.finditer(r"^##\s+\[(.+?)\]\((https?://[^)]+)\)", body, re.M):
        rows.append({"title": _strip(match.group(1)), "url": match.group(2), "body": ""})
        if len(rows) >= n:
            break
    return rows

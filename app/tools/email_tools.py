"""EmailTool - real Gmail operations over the Gmail API v1."""

from __future__ import annotations

import asyncio
import base64
import html as html_lib
import logging
import re
from email.message import EmailMessage
from typing import Any

from googleapiclient.errors import HttpError

from app.services.google_auth import GoogleNotConnected, get_service, run_google

logger = logging.getLogger(__name__)

_METADATA_HEADERS = ["From", "To", "Subject", "Date"]
_BLOCK_TAGS = re.compile(r"(?i)<\s*(br|/p|/div|/tr|/li|/h[1-6]|/table)\s*/?>")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def _subject_from(body: str) -> str:
    """A short, sensible subject when the caller did not supply one.

    Asking the user "what subject?" for every mail is friction; a derived
    subject is always better than blocking the send.
    """
    for raw in (body or "").splitlines():
        line = re.sub(r"^[\s>*#\-•]+", "", raw).strip()
        line = re.sub(r"[*_`]+", "", line)
        if line:
            line = line[:90].rstrip(" .,;:")
            return line[:1].upper() + line[1:]
    return "Message from your assistant"


def _decode(data: str) -> str:
    try:
        return base64.urlsafe_b64decode(data).decode("utf-8", "replace")
    except Exception:  # pragma: no cover - malformed payloads
        return ""


def _html_to_text(markup: str) -> str:
    """Readable plain text from an HTML-only email (no extra dependency)."""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", markup or "")
    text = _BLOCK_TAGS.sub("\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


async def _gmail_service():
    try:
        return await get_service("gmail", "v1")
    except GoogleNotConnected:
        raise
    except Exception as exc:
        raise GoogleNotConnected(
            f"Gmail could not be opened ({type(exc).__name__}: {exc})"
        ) from exc


def _headers(payload: dict[str, Any]) -> dict[str, str]:
    return {h.get("name", ""): h.get("value", "") for h in payload.get("headers", [])}


def _find_part(payload: dict[str, Any], mime: str) -> str:
    if payload.get("mimeType") == mime:
        data = payload.get("body", {}).get("data")
        if data:
            return _decode(data)
    for part in payload.get("parts") or []:
        text = _find_part(part, mime)
        if text:
            return text
    return ""


def _extract_body(payload: dict[str, Any]) -> str:
    """First text/plain part; otherwise convert the HTML alternative to text."""
    plain = _find_part(payload, "text/plain")
    if plain.strip():
        return plain

    rich = _find_part(payload, "text/html")
    if rich.strip():
        return _html_to_text(rich)

    data = payload.get("body", {}).get("data")
    if data:
        text = _decode(data)
        return _html_to_text(text) if payload.get("mimeType") == "text/html" else text
    return ""


class GmailTools:
    """Async Gmail tools: search, read, send."""

    async def search_emails(self, query: str = "", max_results: int = 10) -> str:
        """Search the user's mailbox and list matching messages.

        Args:
            query: Gmail search syntax, e.g. "from:sarah newer_than:7d".
                   Leave empty for the most recent messages.
            max_results: Number of messages to list (1-25).
        """
        max_results = max(1, min(int(max_results), 25))
        try:
            service = await _gmail_service()
        except GoogleNotConnected as exc:
            return str(exc)

        def _list() -> dict:
            return (
                service.users()
                .messages()
                .list(userId="me", q=query or None, maxResults=max_results)
                .execute()
            )

        try:
            data = await run_google(_list)
        except HttpError as exc:
            return f"Gmail search failed: HTTP {exc.resp.status} {exc.reason}"

        messages = data.get("messages") or []
        if not messages:
            if (query or "").strip():
                return f"No emails found for {query!r}."
            return "This mailbox has no emails to show."

        ids = [item["id"] for item in messages]

        # One HTTP batch round-trip instead of ~0.7s per message: fetching 25
        # metadata records one by one took 16s, which looked like "the AI is slow".
        def _batch_fetch() -> dict[str, dict]:
            out: dict[str, dict] = {}
            batch = service.new_batch_http_request()

            def _collect(request_id, response, exception):
                if exception is None and response is not None:
                    out[request_id] = response

            for mid in ids:
                batch.add(
                    service.users()
                    .messages()
                    .get(
                        userId="me",
                        id=mid,
                        format="metadata",
                        metadataHeaders=_METADATA_HEADERS,
                    ),
                    callback=_collect,
                    request_id=mid,
                )
            batch.execute()
            return out

        metas: dict[str, dict] = {}
        try:
            metas = await run_google(_batch_fetch)
        except Exception as exc:  # batch endpoint can be flaky; fall back below
            logger.warning("Gmail batch metadata failed (%s); using parallel gets", exc)

        missing = [mid for mid in ids if mid not in metas]
        if missing:

            def _meta(mid: str) -> dict:
                return (
                    service.users()
                    .messages()
                    .get(
                        userId="me",
                        id=mid,
                        format="metadata",
                        metadataHeaders=_METADATA_HEADERS,
                    )
                    .execute()
                )

            fetched = await asyncio.gather(
                *(run_google(lambda m=mid: _meta(m)) for mid in missing),
                return_exceptions=True,
            )
            for mid, result in zip(missing, fetched):
                if isinstance(result, dict):
                    metas[mid] = result

        rows: list[str] = []
        for message_id in ids:
            meta = metas.get(message_id)
            if meta is None:
                rows.append(f"- id={message_id} (could not load metadata)")
                continue

            headers = _headers(meta.get("payload", {}))
            snippet = html_lib.unescape(meta.get("snippet") or "")
            snippet = re.sub(r"\s+", " ", snippet)[:120]
            subject = html_lib.unescape(headers.get("Subject") or "(none)")
            sender = html_lib.unescape(headers.get("From") or "?")
            rows.append(
                f"- id={message_id} | {headers.get('Date', '?')} | "
                f"From: {sender} | Subject: {subject}\n"
                f"  {snippet}"
            )

        return "\n".join(rows)

    async def read_email(self, message_id: str) -> str:
        """Read the full body of one email by its Gmail message id.

        Args:
            message_id: The id returned by search_emails.
        """
        if not message_id:
            return "Error: message_id is required."
        try:
            service = await _gmail_service()
        except GoogleNotConnected as exc:
            return str(exc)

        def _get() -> dict:
            return service.users().messages().get(userId="me", id=message_id).execute()

        try:
            message = await run_google(_get)
        except HttpError as exc:
            if exc.resp.status in (400, 404):
                return (
                    f"Email {message_id} could not be found - it may have been "
                    "deleted, or the id is wrong."
                )
            return f"Could not read email {message_id}: HTTP {exc.resp.status} {exc.reason}"

        payload = message.get("payload", {})
        headers = _headers(payload)
        body = _extract_body(payload).strip() or "(no readable body)"
        truncated = " (shortened)" if len(body) > 4000 else ""

        return (
            f"From: {html_lib.unescape(headers.get('From', '?'))}\n"
            f"To: {html_lib.unescape(headers.get('To', '?'))}\n"
            f"Subject: {html_lib.unescape(headers.get('Subject', '(none)'))}\n"
            f"Date: {headers.get('Date', '?')}\n"
            f"---{truncated}\n{body[:4000]}"
        )

    async def send_email(self, to: str, subject: str = "", body: str = "") -> str:
        """Send an email from the authenticated Gmail account.

        Args:
            to: Recipient address (comma-separate multiple recipients).
            subject: Email subject. Optional - a clear one is derived from the body
                when omitted, so a missing subject never blocks a send.
            body: Plain-text email body.
        """
        recipients = [a.strip() for a in re.split(r"[,;]+", to or "") if a.strip()]
        if not recipients:
            return "Error: 'to' is required (the recipient's email address)."
        bad = [a for a in recipients if not _EMAIL_RE.fullmatch(a)]
        if bad:
            return "Error: not a valid email address: " + ", ".join(bad)

        subject = " ".join((subject or "").split())[:150] or _subject_from(body)
        body = (body or "").strip() or subject
        to_header = ", ".join(recipients)

        message = EmailMessage()
        message["To"] = to_header
        message["Subject"] = subject
        message.set_content(body)

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")
        try:
            service = await _gmail_service()
        except GoogleNotConnected as exc:
            return str(exc)

        def _send() -> dict:
            return service.users().messages().send(userId="me", body={"raw": raw}).execute()

        try:
            sent = await run_google(_send)
        except HttpError as exc:
            return f"Failed to send email: HTTP {exc.resp.status} {exc.reason}"

        logger.info("Email sent to %s (id=%s)", to_header, sent.get("id"))
        return (
            f"Email sent to {to_header} with subject {subject!r} "
            f"(message id {sent.get('id')})."
        )


email_tools = GmailTools()

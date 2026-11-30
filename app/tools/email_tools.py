"""EmailTool - real Gmail operations over the Gmail API v1."""

from __future__ import annotations

import asyncio
import base64
import logging
from email.message import EmailMessage
from typing import Any

from googleapiclient.errors import HttpError

from app.services.google_auth import GoogleNotConnected, get_service, run_google

logger = logging.getLogger(__name__)

_METADATA_HEADERS = ["From", "To", "Subject", "Date"]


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


def _extract_body(payload: dict[str, Any]) -> str:
    """Depth-first search for the first text/plain part."""
    if payload.get("mimeType") == "text/plain":
        data = payload.get("body", {}).get("data")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", "replace")

    for part in payload.get("parts") or []:
        text = _extract_body(part)
        if text:
            return text

    data = payload.get("body", {}).get("data")
    if data:
        return base64.urlsafe_b64decode(data).decode("utf-8", "replace")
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
            return f"No emails found for query {query!r}."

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
            snippet = (meta.get("snippet") or "").replace("\n", " ")[:120]
            rows.append(
                f"- id={message_id} | {headers.get('Date', '?')} | "
                f"From: {headers.get('From', '?')} | Subject: {headers.get('Subject', '(none)')}\n"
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
            return f"Could not read email {message_id}: HTTP {exc.resp.status} {exc.reason}"

        payload = message.get("payload", {})
        headers = _headers(payload)
        body = _extract_body(payload).strip() or "(no plain-text body)"

        return (
            f"From: {headers.get('From', '?')}\n"
            f"To: {headers.get('To', '?')}\n"
            f"Subject: {headers.get('Subject', '(none)')}\n"
            f"Date: {headers.get('Date', '?')}\n"
            f"---\n{body[:4000]}"
        )

    async def send_email(self, to: str, subject: str, body: str) -> str:
        """Send an email from the authenticated Gmail account.

        Args:
            to: Recipient address (comma-separate multiple recipients).
            subject: Email subject.
            body: Plain-text email body.
        """
        if not to or not subject:
            return "Error: both 'to' and 'subject' are required."

        message = EmailMessage()
        message["To"] = to
        message["Subject"] = subject
        message.set_content(body or "")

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

        logger.info("Email sent to %s (id=%s)", to, sent.get("id"))
        return f"Email sent to {to} with subject {subject!r} (message id {sent.get('id')})."


email_tools = GmailTools()

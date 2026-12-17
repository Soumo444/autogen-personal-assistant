"""EmailTool - real Gmail operations over the Gmail API v1.

Sending is the part users judge hardest, so this module is deliberately strict:

* the body is normalised before it leaves (real line breaks, no markdown);
* a recipient must come from the user's own request, never silently from the
  signed-in account;
* transient Gmail errors are retried and an expired token is refreshed once;
* replies, drafts, edits and deletes are first-class tools.
"""

from __future__ import annotations

import asyncio
import base64
import html as html_lib
import logging
import re
from email.message import EmailMessage
from email.utils import parseaddr
from typing import Any, Callable, TypeVar

from googleapiclient.errors import HttpError

from app.services import google_auth
from app.services.google_auth import GoogleNotConnected, get_service, run_google

logger = logging.getLogger(__name__)

T = TypeVar("T")

_METADATA_HEADERS = ["From", "To", "Cc", "Subject", "Date", "Message-ID", "References"]
_READ_HEADERS = ["From", "To", "Cc", "Subject", "Date", "Message-ID", "References"]
_BLOCK_TAGS = re.compile(r"(?i)<\s*(br|/p|/div|/tr|/li|/h[1-6]|/table)\s*/?>")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

# Free models sometimes emit the two characters "\n" instead of a line break.
_ESCAPED_NL = re.compile(r"\\r\\n|\\n|\\r|\\t")
_MD_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_MD_HEAD = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_MD_RULE = re.compile(r"(?m)^[ \t]*([-*_])\1{2,}[ \t]*$")
_MD_BULLET = re.compile(r"(?m)^[ \t]*[-*+][ \t]+")
_SIGNOFF = re.compile(
    r"(?im)^(?:best|kind|warm|warmest|with)\s*(?:regards|wishes|thanks|sincerely|cheers)[,!.]?\s*$"
    r"|^(?:regards|thanks|thank you|sincerely|cheers)[,!.]?\s*$"
)
_SELF_ASK = re.compile(
    r"\b(?:to|email|mail|send|cc|bcc|forward)\s+me\b|\bmyself\b"
    r"|\bmy own (?:address|mail|email|inbox)\b",
    re.IGNORECASE,
)
_RETRY_STATUS = {429, 500, 502, 503, 504}

# The user's current request, set by the orchestrator for the length of a run.
# It is the only trusted source for "who did the user ask me to email"; the
# signed-in account is deliberately not a fallback.
_current_request = ""


def set_request_text(text: str) -> None:
    global _current_request
    _current_request = (text or "")[:8000]


def clear_request_text() -> None:
    global _current_request
    _current_request = ""


def current_request_text() -> str:
    return _current_request


# --------------------------------------------------------------------------- #
#  Text helpers
# --------------------------------------------------------------------------- #
def _plain(text: str) -> str:
    """Make model output safe to put in a plain-text email.

    Converts literal ``\\n`` into real breaks, drops markdown that would show up
    as asterisks, and normalises bullets and blank lines.
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _ESCAPED_NL.sub(lambda m: "\t" if m.group(0) == "\\t" else "\n", text)
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_HEAD.sub("", text)
    text = _MD_RULE.sub("", text)
    text = _MD_BULLET.sub("• ", text)
    text = text.replace("`", "")
    text = re.sub(r"(?m)[ \t]+$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ensure_signoff(text: str) -> str:
    """The user asked for a sign-off on every mail; add a plain one if missing."""
    if not text:
        return text
    tail = "\n".join(text.splitlines()[-4:])
    if _SIGNOFF.search(tail):
        return text
    return text.rstrip() + "\n\nRegards,"


def _subject_from(body: str) -> str:
    """A short, sensible subject when the caller did not supply one.

    Asking the user "what subject?" for every mail is friction; a derived
    subject is always better than blocking the send.
    """
    for raw in _plain(body).splitlines():
        line = re.sub(r"^[\s>*#\-•]+", "", raw).strip()
        line = re.sub(r"[*_`]+", "", line)
        if line:
            line = line[:90].rstrip(" .,;:")
            return line[:1].upper() + line[1:]
    return "Message from your assistant"


def _clean_subject(subject: str, body: str) -> str:
    text = " ".join(_plain(subject or "").split())
    if not text:
        text = _subject_from(body)
    return text[:150]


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


# --------------------------------------------------------------------------- #
#  Recipients
# --------------------------------------------------------------------------- #
def _parse_recipients(*fields: str) -> list[str]:
    """Split addresses, accepting ``Name <addr>`` and comma/semicolon lists."""
    out: list[str] = []
    seen: set[str] = set()
    for field in fields:
        for chunk in re.split(r"[,;]+", field or ""):
            chunk = chunk.strip()
            if not chunk:
                continue
            address = (parseaddr(chunk)[1] or chunk).strip().strip("<>").strip()
            key = address.lower()
            if address and key not in seen:
                seen.add(key)
                out.append(address)
    return out


def _own_address() -> str:
    try:
        return (google_auth.user_email(google_auth.active_user()) or "").lower()
    except Exception:  # pragma: no cover - defensive
        return ""


def _recipient_problem(recipients: list[str]) -> str | None:
    """Reject recipients the user did not actually ask for.

    The common failure this prevents: the model picks the signed-in account
    instead of the person named in the request.
    """
    prompt = _current_request or ""
    named = {a.lower() for a in _EMAIL_RE.findall(prompt)}
    own = _own_address()
    allow_self = bool(_SELF_ASK.search(prompt))

    if named:
        allowed = set(named)
        if allow_self and own:
            allowed.add(own)
        extra = [r for r in recipients if r.lower() not in allowed]
        if extra:
            hint = ""
            if own and any(r.lower() == own for r in extra):
                hint = " (" + own + " is the signed-in account, not the person named.)"
            return (
                "Error: the user's request does not name "
                + ", ".join(extra)
                + hint
                + ". It names "
                + (", ".join(sorted(allowed)) or "no address")
                + ". Send only to the addresses in the request, or ask which one they mean."
            )
        return None

    if own and not allow_self and any(r.lower() == own for r in recipients):
        return (
            "Error: "
            + own
            + " is the signed-in account, not a recipient the user named. "
            "Ask for the recipient's address, or reuse one from earlier in this conversation."
        )
    return None


# --------------------------------------------------------------------------- #
#  Gmail plumbing
# --------------------------------------------------------------------------- #
async def _gmail_service():
    try:
        return await get_service("gmail", "v1")
    except GoogleNotConnected:
        raise
    except Exception as exc:
        logger.warning("Gmail service build failed: %s", exc)
        raise GoogleNotConnected(
            "Gmail could not be opened just now. Try again; if it repeats, "
            "click 'Connect Google'."
        ) from exc


def _status(exc: HttpError) -> int:
    return getattr(getattr(exc, "resp", None), "status", 0) or 0


def _http_message(exc: HttpError) -> str:
    status = _status(exc)
    if status in (401, 403):
        return "Gmail refused the request. Click 'Connect Google' to renew access, then try again."
    if status == 429:
        return "Gmail is rate-limiting right now. Wait a few seconds, then try again."
    if status == 404:
        return "That email could not be found. It may have been deleted."
    if status == 400:
        return "Gmail rejected that as invalid. Check the address or id, then try again."
    return "Gmail did not complete that request just now. Try again in a moment."


async def _call(fn: Callable[[Any], T], *, tries: int = 3) -> T:
    """Run one Gmail call, retrying transient errors and a stale token once."""
    service = await _gmail_service()
    attempt = 0
    while True:
        try:
            return await run_google(lambda: fn(service))
        except HttpError as exc:
            attempt += 1
            status = _status(exc)
            if status == 401 and attempt == 1:
                logger.info("Gmail returned 401; refreshing the token once")
                google_auth.clear_cache()
                service = await _gmail_service()
                continue
            if status in _RETRY_STATUS and attempt < tries:
                await asyncio.sleep(0.6 * attempt)
                continue
            raise


def _build_raw(
    to: str,
    subject: str,
    body: str,
    cc: str = "",
    bcc: str = "",
    in_reply_to: str = "",
    references: str = "",
) -> str:
    message = EmailMessage()
    message["To"] = to
    if cc:
        message["Cc"] = cc
    if bcc:
        message["Bcc"] = bcc
    message["Subject"] = subject
    if in_reply_to:
        message["In-Reply-To"] = in_reply_to
    if references:
        message["References"] = references
    message.set_content(body)
    return base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")


def _prepare(
    to: str,
    subject: str,
    body: str,
    cc: str = "",
    bcc: str = "",
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and normalise one outgoing message."""
    recipients = _parse_recipients(to)
    cc_list = _parse_recipients(cc)
    bcc_list = _parse_recipients(bcc)
    if not recipients:
        return None, "Error: 'to' is required (the recipient's email address)."
    if len(recipients) + len(cc_list) + len(bcc_list) > 20:
        return None, "Error: too many recipients for one email."

    bad = [a for a in recipients + cc_list + bcc_list if not _EMAIL_RE.fullmatch(a)]
    if bad:
        return None, "Error: not a valid email address: " + ", ".join(bad)

    problem = _recipient_problem(recipients + cc_list + bcc_list)
    if problem:
        return None, problem

    text = _ensure_signoff(_plain(body))
    if not text:
        return None, "Error: the email body is empty."
    subject_text = _clean_subject(subject, text)

    return (
        {
            "to": ", ".join(recipients),
            "cc": ", ".join(cc_list),
            "bcc": ", ".join(bcc_list),
            "subject": subject_text,
            "body": text,
            "raw": _build_raw(
                ", ".join(recipients), subject_text, text, ", ".join(cc_list), ", ".join(bcc_list)
            ),
        },
        None,
    )


# --------------------------------------------------------------------------- #
#  Tools
# --------------------------------------------------------------------------- #
class GmailTools:
    """Async Gmail tools: search, read, send, reply, draft, edit, delete."""

    async def search_emails(self, query: str = "", max_results: int = 10) -> str:
        """Search the user's mailbox and list matching messages.

        Args:
            query: Gmail search syntax, e.g. "from:sarah newer_than:7d".
                   Leave empty for the most recent messages.
            max_results: Number of messages to list (1-25).
        """
        max_results = max(1, min(int(max_results or 10), 25))
        try:
            data = await _call(
                lambda s: s.users()
                .messages()
                .list(userId="me", q=query or None, maxResults=max_results)
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Gmail search failed. " + _http_message(exc)

        messages = data.get("messages") or []
        if not messages:
            if (query or "").strip():
                return f"No emails found for {query!r}."
            return "This mailbox has no emails to show."

        ids = [item["id"] for item in messages]

        # One HTTP batch round-trip instead of ~0.7s per message: fetching 25
        # metadata records one by one took 16s, which looked like "the AI is slow".
        def _batch(service: Any) -> dict[str, dict]:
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
            metas = await _call(_batch)
        except Exception as exc:  # batch endpoint can be flaky; fall back below
            logger.warning("Gmail batch metadata failed (%s); using parallel gets", exc)

        missing = [mid for mid in ids if mid not in metas]
        if missing:
            fetched = await asyncio.gather(
                *(
                    _call(
                        lambda s, m=mid: s.users()
                        .messages()
                        .get(
                            userId="me",
                            id=m,
                            format="metadata",
                            metadataHeaders=_METADATA_HEADERS,
                        )
                        .execute()
                    )
                    for mid in missing
                ),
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
            message = await _call(
                lambda s: s.users().messages().get(userId="me", id=message_id).execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            if _status(exc) in (400, 404):
                return (
                    f"Email {message_id} could not be found - it may have been "
                    "deleted, or the id is wrong."
                )
            return f"Could not read email {message_id}. " + _http_message(exc)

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

    async def send_email(
        self,
        to: str,
        subject: str = "",
        body: str = "",
        cc: str = "",
        bcc: str = "",
    ) -> str:
        """Send an email from the authenticated Gmail account.

        Args:
            to: Recipient address (comma-separate multiple recipients).
            subject: Email subject. Optional - a clear one is derived from the body
                when omitted, so a missing subject never blocks a send.
            body: Plain-text email body. Write real line breaks, not the characters \\n.
            cc: Optional comma-separated Cc addresses.
            bcc: Optional comma-separated Bcc addresses.
        """
        prepared, error = _prepare(to, subject, body, cc, bcc)
        if error or prepared is None:
            return error or "Error: could not prepare that email."

        try:
            sent = await _call(
                lambda s: s.users()
                .messages()
                .send(userId="me", body={"raw": prepared["raw"]})
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Failed to send the email. " + _http_message(exc)

        logger.info("Email sent to %s (id=%s)", prepared["to"], sent.get("id"))
        return (
            f"Email sent to {prepared['to']} with subject {prepared['subject']!r} "
            f"(message id {sent.get('id')})."
        )

    async def reply_email(self, message_id: str, body: str, reply_all: bool = False) -> str:
        """Reply to a message in the same thread, addressed to its sender.

        Args:
            message_id: The id of the email being replied to (from search_emails).
            body: Plain-text reply body. Write real line breaks, not the characters \\n.
            reply_all: Also include the original To/Cc recipients.
        """
        if not message_id:
            return "Error: message_id is required."
        try:
            original = await _call(
                lambda s: s.users()
                .messages()
                .get(
                    userId="me",
                    id=message_id,
                    format="metadata",
                    metadataHeaders=_READ_HEADERS,
                )
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not open that email to reply. " + _http_message(exc)

        headers = _headers(original.get("payload", {}))
        sender = parseaddr(headers.get("From", ""))[1]
        if not sender:
            return "That email has no usable sender address, so a reply cannot be addressed."

        recipients = [sender]
        if reply_all:
            own = _own_address()
            for field in ("To", "Cc"):
                for address in _parse_recipients(headers.get(field, "")):
                    if address.lower() == own:
                        continue
                    if address.lower() not in {r.lower() for r in recipients}:
                        recipients.append(address)

        subject = (headers.get("Subject") or "").strip()
        if subject and not subject.lower().startswith("re:"):
            subject = "Re: " + subject
        message_id_header = (headers.get("Message-ID") or "").strip()
        references = (headers.get("References") or "").strip()
        if message_id_header:
            references = (references + " " + message_id_header).strip()

        text = _ensure_signoff(_plain(body))
        if not text:
            return "Error: the reply body is empty."
        subject = _clean_subject(subject, text)

        raw = _build_raw(
            ", ".join(recipients),
            subject,
            text,
            in_reply_to=message_id_header,
            references=references,
        )
        payload: dict[str, Any] = {"raw": raw}
        if original.get("threadId"):
            payload["threadId"] = original["threadId"]

        try:
            sent = await _call(
                lambda s: s.users().messages().send(userId="me", body=payload).execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Failed to send the reply. " + _http_message(exc)

        return (
            f"Reply sent to {', '.join(recipients)} in the same thread "
            f"with subject {subject!r} (message id {sent.get('id')})."
        )

    async def create_draft(
        self,
        to: str,
        subject: str = "",
        body: str = "",
        cc: str = "",
    ) -> str:
        """Save a new draft without sending it.

        Args:
            to: Recipient address (comma-separate multiple recipients).
            subject: Optional subject; derived from the body when omitted.
            body: Plain-text body. Write real line breaks, not the characters \\n.
            cc: Optional comma-separated Cc addresses.
        """
        prepared, error = _prepare(to, subject, body, cc)
        if error or prepared is None:
            return error or "Error: could not prepare that draft."

        try:
            draft = await _call(
                lambda s: s.users()
                .drafts()
                .create(userId="me", body={"message": {"raw": prepared["raw"]}})
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not save the draft. " + _http_message(exc)

        return (
            f"Draft saved (draft id {draft.get('id')}) to {prepared['to']} "
            f"with subject {prepared['subject']!r}. Send it with send_draft when ready."
        )

    async def update_draft(
        self,
        draft_id: str,
        to: str = "",
        subject: str = "",
        body: str = "",
        cc: str = "",
    ) -> str:
        """Replace the contents of an existing draft.

        Args:
            draft_id: The draft id (not the message id) returned by create_draft.
            to: New recipients; leave empty to keep the existing ones.
            subject: New subject; leave empty to keep the existing one.
            body: New body; leave empty to keep the existing one.
            cc: New Cc addresses; leave empty to keep the existing ones.
        """
        if not draft_id:
            return "Error: draft_id is required."
        try:
            draft = await _call(
                lambda s: s.users().drafts().get(userId="me", id=draft_id, format="full").execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not open that draft. " + _http_message(exc)

        message = draft.get("message") or {}
        payload = message.get("payload") or {}
        headers = _headers(payload)
        prepared, error = _prepare(
            to or headers.get("To", ""),
            subject or headers.get("Subject", ""),
            body or _extract_body(payload),
            cc or headers.get("Cc", ""),
        )
        if error or prepared is None:
            return error or "Error: could not prepare that draft."

        try:
            await _call(
                lambda s: s.users()
                .drafts()
                .update(userId="me", id=draft_id, body={"message": {"raw": prepared["raw"]}})
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not update the draft. " + _http_message(exc)

        return (
            f"Draft {draft_id} updated: to {prepared['to']}, "
            f"subject {prepared['subject']!r}. Send it with send_draft."
        )

    async def send_draft(self, draft_id: str) -> str:
        """Send an existing draft.

        Args:
            draft_id: The draft id returned by create_draft or update_draft.
        """
        if not draft_id:
            return "Error: draft_id is required."
        try:
            sent = await _call(
                lambda s: s.users().drafts().send(userId="me", body={"id": draft_id}).execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not send that draft. " + _http_message(exc)
        return f"Draft {draft_id} sent (message id {sent.get('id')})."

    async def list_drafts(self, max_results: int = 10) -> str:
        """List saved drafts.

        Args:
            max_results: How many drafts to show (1-25).
        """
        max_results = max(1, min(int(max_results or 10), 25))
        try:
            data = await _call(
                lambda s: s.users()
                .drafts()
                .list(userId="me", maxResults=max_results)
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not list drafts. " + _http_message(exc)

        drafts = data.get("drafts") or []
        if not drafts:
            return "There are no saved drafts."

        fetched = await asyncio.gather(
            *(
                _call(
                    lambda s, d=d: s.users()
                    .drafts()
                    .get(
                        userId="me",
                        id=d["id"],
                        format="metadata",
                    )
                    .execute()
                )
                for d in drafts
            ),
            return_exceptions=True,
        )

        rows: list[str] = []
        for item, result in zip(drafts, fetched):
            if not isinstance(result, dict):
                rows.append(f"- draft id={item.get('id')} (could not load details)")
                continue
            headers = _headers((result.get("message") or {}).get("payload", {}))
            rows.append(
                f"- draft id={item.get('id')} | To: {headers.get('To', '?')} | "
                f"Subject: {headers.get('Subject', '(none)')}"
            )
        return "\n".join(rows)

    async def edit_email(
        self,
        message_id: str,
        to: str = "",
        subject: str = "",
        body: str = "",
        cc: str = "",
    ) -> str:
        """Create a corrected draft for a message.

        Gmail does not allow editing a message that was already sent, so this
        copies it into a draft with the requested changes. Use update_draft for
        an existing draft and send_draft to send the corrected version.

        Args:
            message_id: The id of the message to correct.
            to: New recipients; leave empty to keep the original ones.
            subject: New subject; leave empty to keep the original one.
            body: New body; leave empty to keep the original one.
            cc: New Cc addresses; leave empty to keep the original ones.
        """
        if not message_id:
            return "Error: message_id is required."
        try:
            original = await _call(
                lambda s: s.users().messages().get(userId="me", id=message_id).execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not open that email. " + _http_message(exc)

        payload = original.get("payload", {})
        headers = _headers(payload)
        prepared, error = _prepare(
            to or headers.get("To", ""),
            subject or headers.get("Subject", ""),
            body or _extract_body(payload),
            cc or headers.get("Cc", ""),
        )
        if error or prepared is None:
            return error or "Error: could not prepare the corrected draft."

        try:
            draft = await _call(
                lambda s: s.users()
                .drafts()
                .create(userId="me", body={"message": {"raw": prepared["raw"]}})
                .execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not save the corrected draft. " + _http_message(exc)

        return (
            "Gmail cannot edit a message that was already sent, so I saved a corrected "
            f"draft instead (draft id {draft.get('id')}) to {prepared['to']} with subject "
            f"{prepared['subject']!r}. Send it with send_draft; the original can be moved "
            "to Trash with delete_email if it should not stand."
        )

    async def delete_email(self, message_id: str, permanent: bool = False) -> str:
        """Delete an email by moving it to Trash (or permanently).

        Args:
            message_id: The id returned by search_emails.
            permanent: When true, delete permanently instead of using Trash.
        """
        if not message_id:
            return "Error: message_id is required."
        try:
            if permanent:
                await _call(
                    lambda s: s.users().messages().delete(userId="me", id=message_id).execute()
                )
                return f"Email {message_id} permanently deleted."
            await _call(
                lambda s: s.users().messages().trash(userId="me", id=message_id).execute()
            )
        except GoogleNotConnected as exc:
            return str(exc)
        except HttpError as exc:
            return "Could not delete that email. " + _http_message(exc)
        return f"Email {message_id} moved to Trash (recoverable for 30 days)."


email_tools = GmailTools()

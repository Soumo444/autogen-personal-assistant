"""Gmail tool tests: payload handling only, no network and no real mailbox."""

from __future__ import annotations

import asyncio
import base64
import importlib

email_tools = importlib.import_module("app.tools.email_tools")


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("utf-8")


def test_plain_text_body_wins_over_html():
    payload = {
        "mimeType": "multipart/alternative",
        "parts": [
            {"mimeType": "text/plain", "body": {"data": _b64("plain version")}},
            {"mimeType": "text/html", "body": {"data": _b64("<p>html version</p>")}},
        ],
    }
    assert email_tools._extract_body(payload) == "plain version"


def test_html_only_email_becomes_readable_text():
    payload = {
        "mimeType": "text/html",
        "body": {"data": _b64("<div>Your code is <b>123456</b><br>Thanks &amp; regards</div>")},
    }
    body = email_tools._extract_body(payload)
    assert "123456" in body
    assert "Thanks & regards" in body
    assert "<" not in body


def test_nested_parts_are_searched():
    payload = {
        "mimeType": "multipart/mixed",
        "parts": [
            {"mimeType": "multipart/alternative", "parts": [{"mimeType": "text/plain", "body": {"data": _b64("deep body")}}]},
            {"mimeType": "application/pdf", "body": {"attachmentId": "x"}},
        ],
    }
    assert email_tools._extract_body(payload) == "deep body"


def test_missing_body_is_empty_not_an_error():
    assert email_tools._extract_body({"mimeType": "text/plain", "body": {}}) == ""


def test_bad_base64_does_not_raise():
    assert email_tools._decode("not-valid-@@") == ""


def test_html_to_text_drops_scripts_and_styles():
    text = email_tools._html_to_text(
        "<style>.x{color:red}</style><p>Hello</p><script>alert(1)</script><p>World</p>"
    )
    assert "alert(1)" not in text
    assert "color:red" not in text
    assert "Hello" in text and "World" in text


def test_subject_is_derived_from_the_body_instead_of_asking():
    assert email_tools._subject_from("Hi Priya,\n\nHere is the project update.") == (
        "Hi Priya"
    )
    assert email_tools._subject_from("- **AI/ML guidance** for your project") == (
        "AI/ML guidance for your project"
    )
    assert email_tools._subject_from("   \n\n") == "Message from your assistant"


def test_multiple_recipients_are_accepted_and_bad_ones_are_named(monkeypatch):
    async def _not_connected():
        raise email_tools.GoogleNotConnected("Google is not connected for this browser.")

    monkeypatch.setattr(email_tools, "_gmail_service", _not_connected)

    async def run(to):
        return await email_tools.email_tools.send_email(to, "", "Body text")

    ok = asyncio.run(run("a@example.com, b@example.com"))
    assert "not connected" in ok.lower(), "valid recipients should reach the Gmail step"

    bad = asyncio.run(run("a@example.com, not-an-address"))
    assert "not-an-address" in bad
    assert "valid email" in bad.lower()


# --------------------------------------------------------------------------- #
#  Body writing
# --------------------------------------------------------------------------- #
def test_literal_backslash_n_becomes_a_real_line_break():
    text = email_tools._plain(
        "Hi Soumo,\\n\\nThe meeting is at 5 PM.\\n\\nRegards,\\nSoumojit Sarkar"
    )
    assert "\\n" not in text
    assert "Hi Soumo,\n\nThe meeting is at 5 PM." in text
    assert text.endswith("Soumojit Sarkar")


def test_markdown_never_reaches_the_recipient():
    text = email_tools._plain("**Important**\n- first point\n`code`\n## Heading")
    assert "**" not in text
    assert "`" not in text
    assert "##" not in text
    assert "• first point" in text


def test_signoff_is_added_only_when_missing():
    assert email_tools._ensure_signoff("Short note.").endswith("Regards,")
    already = "Bye.\n\nRegards,\nSoumo"
    assert email_tools._ensure_signoff(already) == already


def test_subject_ignores_literal_newlines():
    assert email_tools._clean_subject("Meeting\\ntomorrow", "") == "Meeting tomorrow"


# --------------------------------------------------------------------------- #
#  Recipients
# --------------------------------------------------------------------------- #
def test_recipient_must_come_from_the_request(monkeypatch):
    monkeypatch.setattr(email_tools, "_own_address", lambda: "me@example.com")
    email_tools.set_request_text("mail priya@example.com about the meeting")
    try:
        prepared, error = email_tools._prepare("me@example.com", "", "Body")
        assert prepared is None
        assert "priya@example.com" in error

        prepared, error = email_tools._prepare("priya@example.com", "", "Body")
        assert error is None
        assert prepared["to"] == "priya@example.com"
    finally:
        email_tools.clear_request_text()


def test_signed_in_account_is_allowed_only_when_the_user_says_me(monkeypatch):
    monkeypatch.setattr(email_tools, "_own_address", lambda: "me@example.com")

    email_tools.set_request_text("email me the weather summary")
    try:
        prepared, error = email_tools._prepare("me@example.com", "", "Body")
        assert error is None and prepared["to"] == "me@example.com"
    finally:
        email_tools.clear_request_text()

    email_tools.set_request_text("send the update to priya@example.com")
    try:
        prepared, error = email_tools._prepare("me@example.com", "", "Body")
        assert prepared is None and "signed-in" in error
    finally:
        email_tools.clear_request_text()


def test_send_email_stops_before_gmail_when_the_recipient_is_wrong(monkeypatch):
    monkeypatch.setattr(email_tools, "_own_address", lambda: "me@example.com")
    email_tools.set_request_text("send an update to priya@example.com")
    try:
        reply = asyncio.run(
            email_tools.email_tools.send_email("me@example.com", "", "Body")
        )
    finally:
        email_tools.clear_request_text()
    assert reply.startswith("Error:")
    assert "priya@example.com" in reply


# --------------------------------------------------------------------------- #
#  Reply / delete
# --------------------------------------------------------------------------- #
def test_reply_threads_to_the_sender(monkeypatch):
    sent: dict = {}

    class _Req:
        def __init__(self, result):
            self.result = result

        def execute(self):
            return self.result

    class _Svc:
        def users(self):
            return self

        def messages(self):
            return self

        def get(self, **kwargs):
            return _Req(
                {
                    "threadId": "thread-1",
                    "payload": {
                        "headers": [
                            {"name": "From", "value": "Priya <priya@example.com>"},
                            {"name": "Subject", "value": "Meeting"},
                            {"name": "Message-ID", "value": "<abc@mail.example.com>"},
                        ]
                    },
                }
            )

        def send(self, **kwargs):
            sent.update(kwargs)
            return _Req({"id": "sent-1"})

    async def _service():
        return _Svc()

    monkeypatch.setattr(email_tools, "_gmail_service", _service)
    monkeypatch.setattr(email_tools, "_own_address", lambda: "me@example.com")

    reply = asyncio.run(
        email_tools.email_tools.reply_email("msg-1", "Thanks, see you then.")
    )
    assert "Reply sent to priya@example.com" in reply

    import email as email_lib

    raw = base64.urlsafe_b64decode(sent["body"]["raw"])
    message = email_lib.message_from_bytes(raw)
    assert message["To"] == "priya@example.com"
    assert message["Subject"] == "Re: Meeting"
    assert message["In-Reply-To"] == "<abc@mail.example.com>"
    assert sent["body"]["threadId"] == "thread-1"
    body = message.get_payload(decode=True).decode("utf-8")
    assert "Thanks, see you then." in body


def test_run_sets_and_clears_the_email_request_context(monkeypatch):
    """The recipient guard reads the user's request; the runner must supply it.

    Regression: `email_tools` is the GmailTools *instance* in personal_agents,
    so calling a module-level helper through it crashed every live chat.
    """
    import importlib

    from app.agents import personal_agents as pa

    email_mod = importlib.import_module("app.tools.email_tools")
    orchestrator = pa.PersonalAssistantOrchestrator()
    seen: dict = {}

    class _FakeAgent:
        async def run(self, task=None):
            seen["context"] = email_mod.current_request_text()
            return None

    async def _fake_start():
        orchestrator._team = object()

    def _fake_build_direct(profile):
        seen["profile"] = profile
        return _FakeAgent()

    monkeypatch.setattr(orchestrator, "start", _fake_start)
    monkeypatch.setattr(orchestrator, "_direct", object())
    monkeypatch.setattr(orchestrator, "build_direct", _fake_build_direct)
    monkeypatch.setattr(orchestrator, "_task_with_context", lambda task, sid: task)
    monkeypatch.setattr(orchestrator, "_remember", lambda *a, **k: None)
    monkeypatch.setattr(pa.agent_logger, "run_started", lambda *a, **k: None)
    monkeypatch.setattr(pa.agent_logger, "run_finished", lambda *a, **k: None)

    task = "check my mail and make my reminder in calendar"
    asyncio.run(orchestrator.run(task, "test-session", user=None))

    assert seen["profile"] == "all"
    assert seen["context"] == task
    assert email_mod.current_request_text() == ""


def test_delete_uses_trash_by_default_and_delete_when_permanent(monkeypatch):
    calls: list[str] = []

    class _Req:
        def execute(self):
            return {}

    class _Svc:
        def users(self):
            return self

        def messages(self):
            return self

        def trash(self, **kwargs):
            calls.append("trash")
            return _Req()

        def delete(self, **kwargs):
            calls.append("delete")
            return _Req()

    async def _service():
        return _Svc()

    monkeypatch.setattr(email_tools, "_gmail_service", _service)

    assert "Trash" in asyncio.run(email_tools.email_tools.delete_email("m1"))
    assert "permanently" in asyncio.run(
        email_tools.email_tools.delete_email("m1", permanent=True)
    )
    assert calls == ["trash", "delete"]

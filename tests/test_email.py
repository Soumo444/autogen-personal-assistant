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

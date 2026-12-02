"""Gmail tool tests: payload handling only, no network and no real mailbox."""

from __future__ import annotations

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

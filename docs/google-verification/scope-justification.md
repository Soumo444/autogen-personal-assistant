# Scope justification (paste into Verification Center → Data access)

Google asks, for each scope, *why* the app needs it and *why a narrower scope is not
enough*. Keep answers specific to what the app does. Below is text written for this
app; adjust names if you rename it.

---

## `https://www.googleapis.com/auth/gmail.modify`

**Why this scope:** The assistant reads a user's inbox on request (for example "how
many unread emails do I have" or "summarise my 5 latest emails") and sends mail the
user explicitly asks it to send (for example "email the team that the meeting moved to
3pm"). `gmail.modify` is the narrowest scope that covers both reading message content
and sending: `gmail.readonly` cannot send, and `gmail.send` cannot read.

**Why a narrower scope does not work:** The product's core loop is read → reason →
reply/send. Splitting into two scopes would still require the same restricted-scope
review, while making the consent screen harder to understand.

**What we do not do:** We do not read mail in the background, do not build a mailbox
index, do not train models on message content, and do not share message content with
anyone other than the language-model provider that generates the requested answer.

**Data handling:** Message content is held in memory for the duration of a request and
written to a local debug log on the operator's machine. Tokens are stored server-side,
one file per browser session, and are never sent to the browser. Users can disconnect
at any time from the app header, which deletes the stored token.

---

## `https://www.googleapis.com/auth/calendar`

**Why this scope:** The assistant answers calendar questions ("what's on tomorrow"),
finds free slots, and creates or deletes events the user asks for. Read-only access
cannot create the event the user requested; write-only access cannot find a free slot
first.

**Why a narrower scope does not work:** `calendar.readonly` cannot create events, and
`calendar.events` alone does not let the assistant reason about the user's calendar
list when several calendars exist.

**What we do not do:** We do not read calendars other than those the authenticated user
can already see, do not invite attendees without an explicit instruction, and do not
sync or mirror calendar data anywhere.

---

## Limited Use disclosure

The app's use of information received from Google APIs adheres to the
[Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy),
including the Limited Use requirements. Google user data is used only to provide the
user-facing features described above, is not transferred to third parties except as
necessary to provide those features (the configured language-model provider), and is
not used for advertising, profiling or model training.

---

## Reviewer test instructions

1. Open the app URL.
2. Click **Connect Google** and sign in with the test account.
3. On Google's warning screen click **Advanced → Go to assistant (unsafe) → Allow**.
4. Type: `How many unread emails do I have?` → the assistant returns a count.
5. Type: `Create a calendar event called "Review test" tomorrow at 3pm for 30 minutes`
   → the event appears in that account's calendar.
6. Click the account pill in the header to disconnect.

No other credentials are needed. The app has no login of its own; the Google account is
the identity.

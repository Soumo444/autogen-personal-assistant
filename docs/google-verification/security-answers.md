# Security questionnaire — prepared answers

These are the questions Google (and a CASA assessor) most often ask of a Gmail/Calendar
app. Answers describe what this code actually does; verify them against the deployment
before submitting, and change anything that no longer matches.

## Architecture

**Where does the app run?**
On a single machine operated by the developer (a Windows PC behind a Cloudflare
tunnel today; a small VPS is the intended production host). FastAPI serves the UI and
the agent runtime.

**What third parties receive user data?**
The configured language-model provider (OpenRouter, Groq or Google Gemini) receives the
user's question plus the specific email or calendar text a tool returned for that
question, in order to generate the answer. Weather uses Open-Meteo; web search uses
DuckDuckGo (or Tavily if configured). No analytics, no advertising, no data brokers.

**Is data stored?**
An OAuth refresh token per browser session, in `.secrets/users/<session>.json` on the
server, file-permission restricted. Conversation text is kept in memory and in a local
rotating log for debugging. Email bodies are not persisted to a database and are not
indexed.

**How is a token tied to a user?**
An HttpOnly, SameSite=Lax cookie (`ag_sid`) carries a random 32-hex session id. The JWT
subject is that session id. Token files are looked up by that id only; ids are validated
against `^[a-f0-9]{32}$` to prevent path traversal. A visitor with no cookie can never
resolve another visitor's token.

**Can one user read another user's mail?**
No. Each browser session maps to exactly one token file. The owner's local token is only
used when the request arrives on loopback with **no** proxy headers, so tunnel visitors
cannot inherit it. This is covered by automated tests (`tests/test_google_oauth.py`).

## OAuth implementation

**Which flow?** Authorization Code with PKCE. The verifier is stored in an HttpOnly
cookie; `state` is compared with `secrets.compare_digest`.

**Where are secrets kept?** `client_secret.json` and token files live under `.secrets/`,
git-ignored, never served over HTTP. Tokens are never placed in the browser or in URLs.

**Token refresh?** `google-auth` refreshes access tokens automatically; the refresh
token is written back to the same per-session file.

**Scope minimisation?** `gmail.modify` (read + send) and `calendar` (read + create/
delete). See `scope-justification.md` for why narrower scopes are insufficient.

## Data lifecycle

**Deletion on user request?** The header's account pill calls
`POST /auth/google/disconnect`, which deletes that session's token file. Users can also
revoke at `myaccount.google.com/permissions`.

**Retention?** Logs rotate locally; no fixed long-term retention of message content.

**Encryption?** HTTPS in transit (tunnel terminates TLS); tokens at rest are protected by
filesystem permissions on a single-user machine. Full-disk encryption is recommended for
production.

## Limited Use

The app does not use Google user data for advertising, does not sell it, does not use it
to train or improve generalised AI/ML models, and does not allow humans to read it except
with the user's explicit request (the assistant's answer) or for security/debugging of a
specific incident.

## Known limitations to disclose honestly

- The app is not multi-tenant in the SaaS sense: it is one process serving several
  browser sessions on one host.
- The tunnel URL is not permanent in the current setup.
- Free language-model tiers can be rate-limited; the app fails over between providers.

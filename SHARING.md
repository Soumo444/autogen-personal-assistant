# Sharing the assistant with other people

Goal: a friend opens your link, clicks **Connect Google**, approves, and from then
on the assistant reads **their** Gmail, sends from **their** address and books
meetings in **their** calendar. No Google Cloud console for them, no keys, no
JSON, no test-user list to maintain.

## The one thing only you can do (once, ~10 seconds)

Google decides who may sign in, not the app. Your project is currently in
**Testing**, which means Google only permits accounts you list by hand. Switching
it to **Published** removes that gate:

1. Open <https://console.cloud.google.com/auth/audience>
2. Click **Publish app** (confirm if asked)

That is it. You never add a test user again, and you never re-authorise weekly.

### What your visitors see after that

1. Click **Connect Google**
2. Google says *"Google hasn't verified this app"* → **Advanced** →
   **Go to assistant (unsafe)**
3. **Allow**

That warning is normal for a personal app and is Google's documented
["personal use"](https://developers.google.com/identity/protocols/oauth2/production-readiness/restricted-scope-verification#exceptions)
path. The user approves once; their token is stored for their browser only.

## Limits and what changes

| Item | Testing (before) | Published (after) |
|---|---|---|
| Who can sign in | Only accounts you add as test users | **Any Google account** |
| Owner work per new user | Add their Gmail in the console | **None** |
| Google warning | "Access blocked — not verified" | "Google hasn't verified this app" → Advanced → proceed |
| Consent lifetime | Refresh token expires after ~7 days | Stays valid until revoked |
| Cap | 100 test users | **100 new users total** while unverified |
| Cost | $0 | **$0** |
| Beyond 100 users | — | Google verification; Gmail scopes also need a paid annual CASA security assessment |

100 users is the only hard number. It is Google's cap for an unverified app, and
no code change can raise it — verification is the only way, and for `gmail.modify`
that includes a paid third-party security assessment.

## If a specific person is still blocked

Either publish (above), or add just that account:
**Google Auth Platform → Audience → Test users → + Add users** → paste the Gmail
address → Save. They then click **Connect Google** again.

## What the app guarantees

* Each browser is its own identity (`ag_sid` cookie), and its Google token lives
  in `.secrets/users/<session>.json`.
* Visitor A can never read visitor B's mail, and a tunnel visitor never inherits
  the owner's token.
* **Connect Google** in the header doubles as **disconnect** for the current
  browser.
* `GOOGLE_OWNER_FALLBACK=true` (default) reuses `.secrets/token.json` only for a
  direct local browser with no proxy headers, so your own PC needs no click.
  Set it to `false` when sharing publicly to remove that path entirely.
* Revoke any time at <https://myaccount.google.com/permissions>.

## Hosting the link

```powershell
.\.venv\Scripts\python.exe -m scripts.tunnel
```

Prints the public URL, the redirect URI to register once, and the
`PUBLIC_BASE_URL=` line for `.env`. After publishing the app you still register
the tunnel's redirect URI, because Google requires an exact match for web
clients — that is one paste, not one per user.

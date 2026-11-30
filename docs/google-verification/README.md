# Making the app "verified by Google"

This folder is the submission pack for Google OAuth verification. It is written so
that, if you ever decide to pay for the security assessment, you can paste from these
files instead of writing everything from scratch.

> **Read this first:** verification is **not free** for this app, because it requests
> Gmail scopes. Gmail is a *restricted* scope, and Google requires a paid CASA
> security assessment from an authorised third-party lab before it will verify an app
> that touches Gmail. Nothing in this repository can change that.

## What verification actually changes

| | Unverified (now) | Verified |
|---|---|---|
| The "Google hasn't verified this app" screen | Shown once per user, before consent | **Gone** |
| App name + logo on the consent screen | Generic / domain only | Your name and logo |
| OAuth user cap | **100 accounts, lifetime** | Removed |
| Cost to you | $0 | Domain + CASA assessment + your time |
| Timeline | none | Typically several weeks |

Verification does **not** change how sign-in works. Users still click *Connect Google*
and *Allow*. It removes the warning and the 100-user cap.

## The four things only you can supply

1. **A domain you own.** `*.trycloudflare.com` will not pass: it is shared, temporary
   and not yours. A normal domain costs roughly $10/year. Free subdomains
   (`*.github.io`, `*.pages.dev`) can sometimes be used with *URL-prefix* verification
   in Search Console, but Google may still reject them for a restricted-scope app.
2. **Search Console ownership** of that domain.
3. **A demo video** (2–3 minutes) — script in `demo-video-script.md`.
4. **Payment for the CASA assessment** — arranged with an authorised lab from Google's
   list; the price is set by the lab, not by Google.

Everything else is in this folder:

- `scope-justification.md` — the text Google's form asks for, scope by scope
- `demo-video-script.md` — shot-by-shot recording plan
- `security-answers.md` — answers to the common security questionnaire

## Order of operations

1. Buy/attach a domain and point it at this app (reverse proxy or Cloudflare Tunnel
   with a named tunnel — a *quick* tunnel is not enough).
2. Serve `/` and `/privacy` from that domain over HTTPS; put both in
   **Google Auth Platform → Branding → App domain**, with the domain also added under
   **Authorized domains**.
3. Record the demo video following the script.
4. **Verification Center → Data access → Submit** and paste the justifications.
5. Wait for Google's review. Branding is reviewed first; data access second.
6. CASA: Google will tell you when to start it. Book a lab, give them the app, fix
   whatever they report, resubmit.
7. After approval, the warning disappears for all users and the 100 cap is lifted.

## The cheaper decision you should know about

The expensive part is **Gmail**. Calendar scopes are *sensitive*, not *restricted*, so
an app that only reads/books calendar can often be verified without a CASA assessment.

So there are two honest price points:

| App scope | Verification | CASA | Practical cost |
|---|---|---|---|
| Gmail + Calendar (this app) | required | **required** | domain + paid assessment |
| Calendar only | required | not required | domain + your time |
| No Google APIs (weather/search only) | not applicable | — | $0 |

For up to 100 friends, staying unverified costs nothing and works today. Verification
is a business decision, not a bug fix.

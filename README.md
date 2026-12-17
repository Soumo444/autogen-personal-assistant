# AutoGen Personal Assistant — 100% free stack

### ▶ Live demo: **[autogen-assistant.onrender.com](https://autogen-assistant.onrender.com)**

> Hosted on Render's free tier, so the first visit after ~15 minutes of inactivity
> takes 30–60 seconds to wake up. Chat works immediately. Signing in with Google shows
> Google's "unverified app" notice once — free apps that request Gmail access cannot be
> verified without Google's paid audit, so click **Advanced → Go to … (unsafe)**. That
> warning is Google's, not the app's, and nothing is stored on the server.


A multi-agent assistant that **acts**: it reads Gmail, books Google Calendar events,
checks live weather, and searches the web — orchestrated by AutoGen's
`MagenticOneGroupChat`, reachable from a built-in web UI, Slack, or a JWT-protected API.

**No paid services are required.** The LLM runs on OpenRouter's free tier; search
falls back to DuckDuckGo with no key; weather needs no key; Slack has a tunnel-free
mode; and the web UI is served locally.

**Works on a phone.** The web UI is responsive: markdown tables collapse into
labelled cards, long links wrap instead of scrolling sideways, the composer stays at
the bottom, and agents are told to answer in short bullets rather than wide tables.

```
Web UI / Slack / HTTP
        │
        ▼
   FastAPI  ──► OAuth2 + JWT
        │
        ▼
 MagenticOneGroupChat (free LLM: ERNIE 5.5 Flash via OpenRouter)
        │
   ┌────┴─────┬──────────┬──────────┐
   ▼          ▼          ▼          ▼
GmailAgent CalendarAgent WeatherAgent SearchAgent
   │          │          │          │
Gmail API  Calendar   Open-Meteo  Google News / HN / SO / Tavily
```

---

## 1. The zero-cost stack

| Component | Provider | Cost | Key needed |
|---|---|---|---|
| Orchestrator LLM | **OpenRouter** `baidu/ernie-5.5-flash-preview:free` | **Free** | 1 free key |
| Web search | DuckDuckGo/Yahoo · Jina Reader · Google News · Bing News · Hacker News · Stack Overflow (keyless) / Brave or Tavily (optional) | **Free** | none |
| Weather | Open-Meteo → wttr.in → MET Norway | **Free** | none |
| Gmail + Calendar | Google APIs | **Free** | OAuth app (free) |
| Slack | Events API or **Socket Mode** | **Free** | free app |
| Web UI + API | FastAPI | **Free** | none |
| AutoGen, libs | open source | **Free** | — |

The only account you must create to start chatting is a **free OpenRouter account**.

---

## 2. Free models + automatic failover

The model list below was read live from `https://openrouter.ai/api/v1/models`.
The free catalog rotates, so the code carries an ordered chain instead of a
single hard-coded model.

| Model | Context | Tools | Structured output | Use it when |
|---|---|---|---|---|
| **`baidu/ernie-5.5-flash-preview:free`** ← default | 1M | ✅ | ✅ | Best all-round: fast, agentic, strong reasoning |
| `particle-ai/particle-1:free` | 1M | ✅ | ✅ | Heavy agentic/coding work |
| `openrouter/free` | routes | ✅ | ✅ | Auto-picks whatever free model is healthy |
| `nvidia/nemotron-3.5-super-vl:free` | 1M | ✅ | ✅ | Strong + vision-language |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 1M | ✅ | ❌ | Strongest raw reasoning |
| `nvidia/nemotron-3.5-lightning:free` | 1M | ✅ | ❌ | Maximum speed |
| `google/gemma-4-31b-it:free` | 262K | ✅ | ✅ | Solid general fallback |
| `google/gemma-4-26b-a4b-it:free` | 262K | ✅ | ✅ | Smaller Gemma fallback |
| `recursive/flint-v1.0:free` | 262K | ✅ | ✅ | Another free option |
| `liquid/lfm-3-1.7b:free` | 262K | ✅ | ✅ | Tiny last-resort model |

**Why ERNIE 5.5 Flash is the default:** it combines a large MoE parameter
count, explicit agentic training, Flash-tier latency, and tool calling. That is
the best balance of *fast + strong + intelligent* on the free tier.

### What happens when a free model is rate-limited

A free-tier 429 no longer kills the run. The client walks an ordered chain:

```
ERNIE 5.5 Flash
  -> Particle-1
  -> openrouter/free
  -> Nemotron Super / Ultra / Lightning
  -> Gemma 4 ...
  -> Gemini (if GEMINI_API_KEY is set)
  -> Groq   (if GROQ_API_KEY is set)
  -> Ollama (if LLM_INCLUDE_OLLAMA=true and it is running)
  -> OpenAI (only if a paid key is configured)
```

If the whole chain fails, it waits and retries the chain (`LLM_FAILOVER_ROUNDS`),
then returns a clear message telling you which free key to add. Failed 429s do
not consume your daily successful-request quota.

Add cross-provider failover with two optional free keys (no card):

```ini
GEMINI_API_KEY=...   # https://aistudio.google.com/apikey
GROQ_API_KEY=...     # https://console.groq.com/keys
```

**Verified live with these keys:** Groq's `openai/gpt-oss-120b` and
`qwen/qwen3.8-27b` both returned correct tool calls. Gemini's key authenticates,
but Google sometimes returns `503 high demand`; the chain simply skips it and
continues. Groq is therefore placed **before** Gemini in the chain.

> **Free-tier limits:** OpenRouter free models are roughly **20 requests/minute**
> and **50 successful requests/day** (more with optional credit). One
> Magentic-One task uses several calls, so budget ~3–8 tasks/day on the pure
> OpenRouter tier. Gemini, Groq, or local Ollama remove that ceiling.

Switching the primary provider is one line in `.env`:

```ini
LLM_PROVIDER=gemini        # or groq | ollama | openrouter | openai
LLM_MODEL=                 # empty = provider default
```

If `LLM_MODEL` is left as an OpenRouter `:free` id while you switch provider,
the code detects the mismatch and uses the provider's default model instead of
failing.

### Speed: one agent for simple requests

Magentic-One is a planner loop: for a single question it spends ~5 model calls
(plan, act, ledger, final answer). That is the right shape for "check my calendar
then book the slot", and the wrong shape for "what's the weather".

So there are two paths:

| Request | Path | Model calls |
|---|---|---|
| Single intent (weather, one inbox question, one booking) | one agent with all tools | 1–2 |
| Any email request, even "send these 5 mails" | one agent, looping over the mails | 2–6 |
| Sequential non-email ("then", "also", long or multi-question) | Magentic-One | 5+ |

Measured on the same machine, Groq carrying the load:

| Request | Before | After |
|---|---|---|
| "Hello" | 25.0 s | **1.4 s** |
| Weather | 26.8 s | **2.8 s** |
| Unread mail count | 33.2 s | **5.3 s** |

Three changes did that:

1. **Fast path** - `AGENT_FAST_PATH=true` (default). Set `false` to force every
   request through Magentic-One.
2. **Per-provider pacing** - the old client waited 3.5 s before *every* call on
   every free provider. Groq now paces at 1.5 s, Gemini 4 s (15 RPM), OpenRouter
   3 s. Override all of them with `LLM_MIN_INTERVAL`.
3. **Gmail batch metadata** - listing 25 messages used to fetch each one
   separately (16 s); it is now one batched request (~1 s).

Failed candidates are parked on disk (`.cache/llm_cooldowns.json`), so a restart
no longer re-tests a provider whose daily quota is already gone.

**It remembers what you already told it.** Within a conversation the agent keeps
the durable details - your name, GitHub link, email addresses - separately from
the short recent-turn recap. A follow-up like "now email that to Priya" uses the
link from ten minutes ago instead of asking you to paste it again. It also
writes a sensible subject when you did not give one, sends every requested mail
in the same run, and only asks a question when a recipient address is genuinely
missing.

**Email safety and tools.** Gmail tools: `search_emails`, `read_email`,
`send_email`, `reply_email`, `create_draft`, `update_draft`, `send_draft`,
`edit_email`, `delete_email`. Bodies are normalised before sending (literal `\n`
becomes a real line break, markdown is stripped, a sign-off is added if missing).
A recipient must be an address the user actually wrote in the request; the
signed-in account is never used as a fallback, so the assistant cannot silently
mail yourself. Replies stay in the original thread. Gmail cannot edit sent mail,
so `edit_email` saves a corrected draft for `send_draft`; `delete_email` moves a
message to Trash, or deletes it permanently with `permanent=true`. Transient
Gmail errors are retried and an expired token is refreshed once. A request that
mixes mail with calendar/weather keeps the full toolset, so "check my mail and
add a reminder" can use both.

---

## 3. Quick start (5 minutes)

```powershell
cd "D:\multi  agnents"

# 1. Python 3.13 venv (uv downloads it if needed)
uv venv --python 3.13 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. Get a free key: https://openrouter.ai/keys  (no card)
notepad .env      # set OPENROUTER_API_KEY=sk-or-...

# 3. Verify and run
.\.venv\Scripts\python.exe -m scripts.check_setup
.\.venv\Scripts\python.exe -m scripts.run_dev
```

Open **http://127.0.0.1:8000** and just chat — the local UI logs in
automatically (loopback-only). No API key to paste.

That is a complete working assistant with weather + web search, no other setup.

---

## 4. Optional upgrades (also free)

### Gmail + Google Calendar

1. https://console.cloud.google.com → new project.
2. Enable **Gmail API** and **Google Calendar API**.
3. OAuth consent screen → External → add your account as a **Test user**.
4. Credentials → **OAuth client ID** — pick the type that matches where it runs:
   - **Desktop app** — local-only use; Google accepts `http://localhost` with no
     extra configuration.
   - **Web application** — required for any hosted copy (Render, tunnel). Under
     *Authorized redirect URIs* add every callback you will use, for example
     `http://localhost:8000/auth/google/callback` and
     `https://<your-service>.onrender.com/auth/google/callback`.

   Download the JSON and save it as `.secrets/client_secret.json` (or
   `.secrets/client_secret_web.json`, which takes priority if both exist).

   A *Desktop* client cannot use an `https://` callback — Google answers
   `Error 400: redirect_uri_mismatch` and the redirect-URI field is not even
   offered. If Connect Google fails on a hosted domain, this is the first thing
   to check.
5. Authorise once:

```powershell
.\.venv\Scripts\python.exe -m scripts.google_oauth_setup
```

Until you do this, the Gmail/Calendar agents reply with a clear "not connected" message
instead of crashing — the rest of the assistant keeps working.

### Share it — each person uses their own Gmail/Calendar

The app is **per-user**: every visitor gets a session cookie and their own Google
token, stored in `.secrets/users/<session>.json`. Visitor A can never read
visitor B's mail, and nobody ever sees the owner's inbox unless they are on the
owner's own machine.

**What you (the owner) do once**

0. **Publish the app** so Google stops restricting sign-in to a hand-written list:
   <https://console.cloud.google.com/auth/audience> → **Publish app**.
   Free, no verification, and it also stops the 7-day re-consent. Visitors then
   pass the normal "unverified app" warning with *Advanced → Go to assistant*.
1. Start a tunnel (both options are free, no card):

```powershell
.\.venv\Scripts\python.exe -m scripts.tunnel                # Cloudflare quick tunnel
.\.venv\Scripts\python.exe -m scripts.tunnel --provider ngrok
```

2. Copy the printed **Redirect URI** (looks like
   `https://<host>/auth/google/callback`) into
   **Google Cloud Console → APIs & Services → Credentials → your OAuth client →
   Authorized redirect URIs → Add URI → Save**.
3. Put the printed line in `.env` and restart the server:

```
PUBLIC_BASE_URL=https://<host>
```

4. Share the public URL.

**What a visitor does**

Click **Connect Google** once, pick their account, approve. That is the whole
setup — no Google Cloud project, no keys, no config. Their token stays in their
browser session and can be removed with the same button.

The sign-in also survives redeploys: the callback keeps an encrypted copy in the
visitor's own browser cookie (bound to that browser and protected with
`JWT_SECRET`), so a deploy that wipes the free disk does not ask everyone to
connect again. **Disconnect** removes both the server copy and the cookie.

Notes:

| Thing | Detail |
|---|---|
| Cloudflare quick tunnel | Random URL each run, no account, rate-limited per IP. Keep it running. |
| ngrok free | Needs a free account + authtoken, but gives a **static** domain so step 2 is done once. |
| Tunnel URL changed | Add the new redirect URI (step 2) and update `PUBLIC_BASE_URL` |
| `Google ready` in the header | Only appears for a direct local browser: it reuses `.secrets/token.json` so your own PC needs no extra click |
| Sharing publicly | Set `GOOGLE_OWNER_FALLBACK=false` for belt-and-braces isolation |
| Google app in "Testing" | Only accounts you pre-add may sign in, and refresh tokens expire after ~7 days. Click **Publish app** once to fix both |
| A friend sees "Access blocked: has not completed verification" | The app is still **Testing**. Click **Publish app** (Google Auth Platform → Audience). After that any Google account can sign in via *Advanced → Go to assistant (unsafe)* — no test-user list, no weekly re-consent, up to 100 users, free |
| "Google hasn't verified this app" warning | Google's screen, shown for every free app that requests Gmail/Calendar access. Click **Advanced → Go to … (unsafe) → Continue**. It cannot be removed without Google's paid CASA security audit; unverified apps are capped at 100 users |

### Slack — two ways, both free

**A. Socket Mode (recommended: no public URL, no ngrok)**

1. Create an app at https://api.slack.com/apps.
2. **Socket Mode → Enable**.
3. **Basic Information → App-Level Tokens → Generate** with `connections:write`
   → copy the `xapp-...` token.
4. **OAuth & Permissions → Bot scopes**: `app_mentions:read`, `chat:write`, `im:history`,
   `im:read`, `im:write` → Install to Workspace → copy `xoxb-...`.
5. `.env`: `SLACK_BOT_TOKEN=xoxb-...` and `SLACK_APP_TOKEN=xapp-...`.
6. Run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_slack_socket
```

**B. Events API (needs a public URL)**

Add `SLACK_SIGNING_SECRET`, run the server, expose it (`ngrok http 8000` free tier or
Cloudflare Tunnel), then set **Event Subscriptions → Request URL** to
`https://<public>/slack/events` and subscribe to `app_mention` + `message.im`.

### Better search and weather (optional)

Both work with **no key at all**, because hosted services block a lot of cloud IPs:

**Weather** tries three free, keyless providers in order:

1. **Open-Meteo** — best data, no key.
2. **wttr.in** — keyless, geocodes and forecasts in one call.
3. **MET Norway** — keyless, government-grade forecast (OpenStreetMap geocoding).

A 429 from one provider is *not* retried (that wasted ~7 s); the next provider
answers instead, and results are cached for 5 minutes. If all three are down the
assistant says live weather is briefly unavailable — it never shows an error code.

**Web search** tries:

1. **DuckDuckGo lite through Jina Reader** (`r.jina.ai`, keyless, ~1 s) — a
   different egress IP, so it keeps working when DuckDuckGo blocks the host
   (the full `html` endpoint answers 422 from Render; `lite` does not).
2. **DuckDuckGo via `ddgs`** (Yahoo/Mojeek backends) — direct, when reachable.
3. **Google News RSS** — first choice for news and "who won…" questions.
   **Bing News RSS** answers the same questions from a different network when
   Google News blocks the host's IP (it does on Render).
4. **Stack Overflow** — first choice for programming questions.
5. **Hacker News** and **Wikipedia** — discussion and encyclopedic facts.

Unrelated result sets are rejected instead of shown, a failing provider is skipped
for 10 minutes, and answers are cached for 5 minutes.

Free upgrades (all no-card, and the app falls back silently if a quota runs out):

| Service | Free tier | Env var |
|---|---|---|
| **Brave Search API** | 2,000 queries/month | `BRAVE_API_KEY` |
| **Tavily** | 1,000 credits/month | `TAVILY_API_KEY` |
| **Serper.dev** | 2,500 starter credits | `SERPER_API_KEY` |

Weather alternatives if you ever want a paid SLA: OpenWeatherMap (1,000 calls/day
free, key required) or Visual Crossing (1,000 records/day free). You do not need
either — the three keyless providers above are enough for personal use.

---

## 5. Project layout

```
app/
├── main.py                  FastAPI app + serves the web UI at /
├── config.py                all settings from .env
├── api/
│   ├── auth.py              OAuth2 password flow -> JWT (+ zero-paste local login)
│   ├── google_oauth.py      per-browser "Continue with Google" (start/callback/status)
│   └── routes.py            /health /info /chat /agents /slack/events
├── agents/
│   ├── personal_agents.py   PersonalAssistantOrchestrator (Magentic-One)
│   └── prompts.py           agent descriptions + system prompts
├── tools/
│   ├── email_tools.py       GmailTools   (search / read / send / reply / drafts / edit / delete)
│   ├── calendar_tools.py    CalendarTools(list / create / free slots)
│   ├── weather_tools.py     WeatherTools (Open-Meteo → wttr.in → MET Norway)
│   └── search_tools.py      SearchTools  (DuckDuckGo/Jina → news → HN → SO)
├── services/
│   ├── llm.py               provider registry (Gemini/Groq/OpenRouter/Ollama/OpenAI)
│   ├── google_auth.py       owner token + per-user tokens, cached per identity
│   ├── slack_service.py     signature verification + messaging
│   ├── slack_handler.py     shared Events API / Socket Mode logic
│   └── logging_service.py   app.log + transcripts.jsonl
├── static/index.html        built-in chat UI (no CDN, offline-capable)
scripts/
├── check_setup.py  google_oauth_setup.py  run_dev.py
├── run_slack_socket.py  smoke_test.py
├── tunnel.py  get_cloudflared.py        public HTTPS for sharing
tests/                       offline test suite
render.yaml                  one-click Render Blueprint (free plan)
```

---

## 6. Run & test

```powershell
# Web UI + API
.\.venv\Scripts\python.exe -m scripts.run_dev

# Slack without a tunnel
.\.venv\Scripts\python.exe -m scripts.run_slack_socket

# Terminal only
.\.venv\Scripts\python.exe -m scripts.smoke_test "What's the weather in Kathmandu tomorrow?"

# Tests (offline, no keys)
.\.venv\Scripts\python.exe -m pytest -q
```

### HTTP API

```powershell
$token = (Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/auth/token `
  -Body @{username="assistant"; password="<API_KEY>"}).access_token

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
  -Headers @{Authorization="Bearer $token"} -ContentType "application/json" `
  -Body '{"message":"Find a free 45-minute slot tomorrow and create a meeting","session_id":"demo"}'
```

Browser sign-in routes (cookie based, used by the UI):

| Route | Purpose |
|---|---|
| `GET /auth/google/start` | Redirects to Google's consent screen |
| `GET /auth/google/callback` | Exchanges the code, stores the token for this browser |
| `GET /auth/google/status` | `{connected, email, owner_mode, available}` |
| `POST /auth/google/disconnect` | Deletes this browser's Google token |

---

## 7. Cost table (honest version)

| Item | Cost |
|---|---|
| OpenRouter free models | **$0** (rate-limited) |
| Gemini free tier | **$0** (rate-limited) |
| Groq free tier | **$0** (rate-limited) |
| Ollama local | **$0**, unlimited, needs ~8 GB RAM |
| DuckDuckGo search | **$0** |
| Open-Meteo | **$0** non-commercial (commercial use needs a paid plan) |
| Google Gmail/Calendar APIs | **$0** (quota) |
| Slack | **$0** for internal use |
| Python, uv, AutoGen, FastAPI | **$0** open source |
| Optional: Tavily | **$0** up to 1,000 credits/month |
| Optional: cloud hosting | $5–20/month (local = $0) |

There is **no mandatory spend**. The only ways to pay are optional: OpenAI models,
Tavily beyond its free tier, or hosting.

---

## 8. How it works

1. The UI (or Slack) sends text to `/chat` (or the Slack handler).
2. `PersonalAssistantOrchestrator` prepends a **factual date/time line** (today,
   weekday, timezone). LLMs have no clock, so this is what makes "tomorrow" and
   "next Monday" resolve correctly instead of to a training-data date.
3. `MagenticOneGroupChat` keeps a **task ledger** and **progress ledger**, selects
   the next agent from its description, and re-plans when stalled (`MAX_STALLS`).
4. Agents are `AssistantAgent`s with async `FunctionTool`s. Google SDK calls run on one
   worker thread so the event loop is never blocked.
5. Every model call goes through the **failover client**: if a free model returns a
   429/5xx, the next free model or provider is tried automatically.
6. The final answer is returned to the UI / posted into the Slack thread, and every
   message is appended to `logs/transcripts.jsonl`.

---

## 9. Security notes

- `.env` and `.secrets/` are gitignored — never commit them.
- `/chat` requires a JWT. The local UI gets one automatically from
  `/auth/local-token`, which only accepts loopback clients; set
  `ALLOW_LOCAL_TOKEN=false` to require `API_KEY` everywhere.
  `/slack/events` requires a valid Slack signature with replay protection;
  Socket Mode is authenticated by the app token.
- Free LLM tiers may log prompts for provider improvement — do not paste secrets or
  sensitive mail content if that matters to you. Switch to Ollama for full privacy.
- Sending email and creating events are irreversible. Prompts require stating
  recipients/times first; add a Slack approval button before production use.
- Set a long random `API_KEY` (32+ chars).

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| "OPENROUTER_API_KEY is not set" | Add the free key from https://openrouter.ai/keys |
| HTTP 429 from the provider | Failover tries the next free model automatically. If all are limited, add `GEMINI_API_KEY` or `GROQ_API_KEY`, or wait for the daily reset |
| "Every free LLM candidate is unavailable" | All free models are rate-limited. Add another free provider key, or wait |
| `free-models-per-day` (OpenRouter) | You used the 50 free requests/day. The app parks those models for an hour and continues on Groq/Gemini; it resets at midnight UTC |
| Groq `400 Tool choice is none` | Fixed: the reflection step now declares no tools instead of `tool_choice="none"` |
| Gemini `400 ... thought_signature` | Fixed: Gemini gets the tool history flattened to plain text, since it rejects tool calls made by another provider |
| Free model returns broken JSON | Text-JSON mode is forced; if it persists, set `LLM_MODEL=particle-ai/particle-1:free` |
| Wrong date in an answer | The real date is injected into every task; check `DEFAULT_TIMEZONE` in `.env` |
| Slack says `invalid_auth` | Reinstall the app after changing scopes |
| Socket Mode won't connect | App-level token needs `connections:write` |
| Gmail/Calendar "not connected" | Save `client_secret.json`, run `google_oauth_setup` |
| `redirect_uri_mismatch` | Add the exact URI printed by `scripts.tunnel` to the OAuth client; scheme, host and `/auth/google/callback` must match |
| A friend's page says "Connect Google" | Expected: each visitor authorises their own account once; nobody needs Google Cloud |
| Cloudflare `429 Tunnelstore request failed` | Quick tunnels are rate-limited per IP — wait a few minutes, or use `--provider ngrok` |
| `Google is not connected for this browser` | Click **Connect Google**; the saved owner token is only used on the owner's own machine |
| Search "temporarily unavailable" | Every free source is cooling down (a provider that fails is skipped for 10 minutes). Retry in a minute, or add a free `BRAVE_API_KEY` / `TAVILY_API_KEY` for the best quality |
| Answers slow | Switch to `groq` (fastest) or `nemotron-3.5-lightning:free` |
| Is my fix live? | `GET /info` returns `commit` — Render sets `RENDER_GIT_COMMIT` on every deploy |

---

## 11. Deploy to Render (free plan, no card)

The repo ships a `render.yaml` Blueprint: free web service, Python 3.12,
`uvicorn` bound to Render's `$PORT`, health check on `/health`.

1. Open `https://render.com/deploy?repo=https://github.com/Soumo444/autogen-personal-assistant`
   and sign in with GitHub. Render reads `render.yaml` and asks only for the
   values marked `sync: false`.
2. Paste the secrets:
   - `GROQ_API_KEY` — required, free at https://console.groq.com/keys
   - `GEMINI_API_KEY`, `OPENROUTER_API_KEY` — optional extra failover
   - `GOOGLE_CLIENT_SECRET_JSON` — the *contents* of `.secrets/client_secret.json`
     (never committed; the file is git-ignored)
3. Add the new callback URL to the same OAuth client in Google Cloud Console:

   ```
   https://<your-service>.onrender.com/auth/google/callback
   ```

4. Open the service URL. `/health` should return `{"status":"ok"}`.

The service is **open to anyone with the link**: `ALLOW_PUBLIC_TOKENS=true` lets
the web UI obtain a per-browser session token behind Render's proxy (no visitor
ever needs your `API_KEY`). Google data is still isolated per session — each
visitor authorises their own account and can only read their own mail. To keep
the shared free LLM quota from being drained, `/chat` is limited to
`CHAT_MAX_PER_MINUTE` (default 12) per IP; set `ALLOW_PUBLIC_TOKENS=false` if you
would rather share the site with only people who have the API key.

Free-plan behaviour worth knowing:

| Symptom | Why | What to do |
|---|---|---|
| First request after ~15 min idle takes 30–60 s | Free instances spin down | Keep a 10-minute ping on `/health`, or use a paid instance |
| Google sign-in is forgotten | Only if `JWT_SECRET` changed, the visitor cleared cookies, or they clicked **Disconnect** | Keep `JWT_SECRET` stable in Render → Environment; otherwise reconnect once |
| "Google OAuth client is missing" on the pill | `GOOGLE_CLIENT_SECRET_JSON` not set | Add the variable in Render → Environment, then redeploy |
| 502 / port error | The app did not bind `$PORT` | Use the exact `startCommand` from `render.yaml` |

The Cloudflare tunnel from section 4 is still handy for demos; Render gives a
stable URL that survives your laptop sleeping.


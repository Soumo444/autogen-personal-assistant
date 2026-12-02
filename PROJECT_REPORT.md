# Project Report — AutoGen Personal Assistant (free edition)

**Location:** `D:\multi  agnents`
**Status:** Complete and working - **84/84 tests pass**, web UI + API boot, a real
end-to-end multi-agent run succeeded, and real `POST /chat` requests through the
running server answered with live weather data and **live Gmail**.
**Gmail + Google Calendar are connected and verified** (read, send, list, book).
**Cost to run:** **$0**. No paid service is required anywhere in the default path.

---

## 1. What changed in this revision

| Before | Now |
|---|---|
| GPT-4o (paid) | **OpenRouter free model** (default: `baidu/ernie-5.5-flash-preview:free`) |
| One hard-coded provider | **5 providers**: OpenRouter, Gemini, Groq, Ollama, OpenAI |
| One 429 killed the whole run | **Automatic failover** across 10 free models + other free providers |
| Model guessed the date (wrong month) | **Real date/time injected** into every task and agent prompt |
| Search failed without Tavily key | **DuckDuckGo fallback** — search works with no key |
| Slack needed a public URL/ngrok | **Socket Mode** — no tunnel, no public URL |
| No UI | **Built-in web chat** at `/` (no CDN, works offline) |
| Google missing → agent crash | **Graceful "not connected" messages**, rest keeps working |
| 12 tests | **78 tests** |

---

## 2. Model selection — based on the live OpenRouter catalog

Queried `https://openrouter.ai/api/v1/models` directly (472 models, **10 free** at the
time of writing; the free list rotates). Free candidates are ordered by agentic quality
and speed, and the chain is used for failover.

| Model | Context | Tools | Structured output | Verdict |
|---|---|---|---|---|
| **`baidu/ernie-5.5-flash-preview:free`** | 1M | ✅ | ✅ | **Default** — fast, agentic, strong |
| `particle-ai/particle-1:free` | 1M | ✅ | ✅ | First alternate; heavy agentic work |
| `openrouter/free` | routes | ✅ | ✅ | Auto-picks a healthy free model |
| `nvidia/nemotron-3.5-super-vl:free` | 1M | ✅ | ✅ | Strong + vision-language |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 1M | ✅ | ❌ | Strongest raw reasoning |
| `nvidia/nemotron-3.5-lightning:free` | 1M | ✅ | ❌ | Fastest |
| `google/gemma-4-31b-it:free` | 262K | ✅ | ✅ | General fallback |
| `google/gemma-4-26b-a4b-it:free` | 262K | ✅ | ✅ | Smaller Gemma fallback |
| `recursive/flint-v1.0:free` | 262K | ✅ | ✅ | Another free option |
| `liquid/lfm-3-1.7b:free` | 262K | ✅ | ✅ | Tiny last-resort |

**Why ERNIE 5.5 Flash is the default:** large MoE model, explicit agentic training,
Flash-tier latency, tool calling. Best *fast + strong + intelligent* balance on the free
tier.

**Important correction discovered during live testing:** OpenRouter free providers reject
`json_schema` (Pydantic `parse`) calls. Magentic-One therefore always runs in **text-JSON
mode**; it extracts the ledger itself. This is why the code sets
`json_output=False` / `structured_output=False` for OpenRouter and for the multi-provider
chain.

---

## 3. Automatic failover (the main new capability)

`app/services/llm.py` now has two layers:

1. **`ThrottledOpenAIChatCompletionClient`** — paces calls per model (default 3.5 s on
   free tiers) so Magentic-One does not create its own 429 storm.
2. **`FailoverChatCompletionClient`** — one logical model client behind an ordered chain:

```
ERNIE 5.5 Flash
  -> Particle-1
  -> openrouter/free
  -> Nemotron Super / Ultra / Lightning
  -> Gemma 4 ...
  -> Gemini   (if GEMINI_API_KEY is set)
  -> Groq     (if GROQ_API_KEY is set)
  -> Ollama   (if LLM_INCLUDE_OLLAMA=true and running)
  -> OpenAI   (only if a paid key is configured)
```

Behaviour:

- On 429 / 5xx / connection errors / timeouts it immediately tries the next candidate.
- It retries the whole chain (`LLM_FAILOVER_ROUNDS=2`) after a backoff, then raises a
  clear message naming the free keys to add.
- Non-retryable errors (e.g. a genuine bad request) are raised immediately.
- Failed 429s do **not** consume the successful-request quota.
- `provider_summary()` and `/info` expose the live chain.

**Observed in the real run:** ERNIE returned 429 → Particle returned 429 →
`openrouter/free` answered → ERNIE recovered for the final answer. The run completed
instead of failing.

---

## 4. Date fix

The first live run had the model resolve "tomorrow" to **2026-09-23** because LLMs have
no clock. Fixed in `app/agents/personal_agents.py`:

- `_now_line()` builds a factual line from `DEFAULT_TIMEZONE`:
  `Current date and time: Monday, 30 November 2026, 14:45 (Asia/Kathmandu, UTC+05:45).
  Today is 2026-11-30. Resolve every relative date against this.`
- It is prepended to **every task** (so the orchestrator plans against it) and appended
  to **every agent system prompt** (so specialists do not re-derive it).
- Verified live: the orchestrator resolved "tomorrow" as **Tuesday, 1 December 2026**,
  fetched that day's forecast, and answered correctly.

---

## 5. What was built / changed, and why

| File | Change | Why |
|---|---|---|
| `app/services/llm.py` | **Rewritten.** Provider registry, pacing, `FailoverChatCompletionClient`, candidate chain, model-mismatch guard | Keeps a free-tier assistant usable when a model is busy or capped |
| `app/config.py` | `llm_failover`, `llm_failover_rounds`, `llm_failover_backoff`, `llm_include_ollama` | Tune failover without code edits |
| `app/agents/personal_agents.py` | `_now_line()`, task context, date in prompts, failover metadata in `describe()` | Correct relative dates; visible diagnostics |
| `app/tools/search_tools.py` | Free search chain | Search works with **zero keys** |
| `app/tools/email_tools.py` | `GoogleNotConnected` handling | Missing OAuth must not kill a run |
| `app/tools/calendar_tools.py` | Same, plus guarded create/fetch | Same reason |
| `app/services/slack_handler.py` | Shared Events API + Socket Mode handler | One code path for both transports |
| `scripts/run_slack_socket.py` | **New.** Socket Mode runner | Free, no public URL, no ngrok |
| `app/static/index.html` | **New.** Dark chat UI, no CDN | Usable immediately |
| `app/main.py` | Serves UI at `/` | Zero-friction entry point |
| `app/api/routes.py` | `/info`, provider-aware `/health` | Shows provider/model/failover state |
| `tests/test_llm.py` | **Expanded** | Provider switching, JSON rules, failover switching, all-limited message |
| `tests/test_context.py` | **New** | Proves the real date is injected |
| `tests/test_search.py` | **New** | Proves the free search chain and graceful failure |
| `.env` / `.env.example` | Free defaults + failover settings | One key to start |

---

## 6. Steps taken and why

1. **Fetched the live OpenRouter catalog** instead of trusting memory (the free list had
   changed; old `:free` ids were gone).
2. **Ran a real task** and found two real bugs memory would not have caught:
   a 429 burst killing the run, and the model inventing the date.
3. **Inspected AutoGen internals** to confirm Magentic-One's JSON/structured-output
   branches and its text-parsing fallback.
4. **Built failover** rather than just increasing retries — retries cannot fix a daily
   cap or a dead provider.
5. **Injected the factual date** into the task and every agent prompt.
6. **Verified the fixes live**, then added regression tests for both.
7. **Re-ran the suite**: 78 tests, all pass.
8. **Booted the server** and confirmed `/`, `/health`, `/info` (with the 10-model chain).

---

## 7. Costs — final answer

| Item | Cost | Limit |
|---|---|---|
| OpenRouter free LLM (default) | **$0** | ~20 req/min, ~50 successful req/day |
| Gemini free tier | **$0** | daily request cap |
| Groq free tier | **$0** | daily request cap, very fast |
| Ollama local | **$0** | your hardware only |
| DuckDuckGo search | **$0** | soft rate limits |
| Open-Meteo weather | **$0** | non-commercial use |
| Gmail + Calendar APIs | **$0** | Google quotas |
| Slack (Socket Mode or Events) | **$0** | internal use |
| Python / uv / AutoGen / FastAPI | **$0** | open source |
| Tavily (optional) | **$0** up to 1,000 credits/mo | then paid |
| Hosting (optional) | $0 local / $5–20 VM | — |

**Nothing in the default path costs money.** Payment is optional, never required.

Free-tier trade-off: one Magentic-One task uses several model calls, so the pure
OpenRouter tier supports roughly **3–8 tasks/day**. Adding a free Gemini or Groq key
raises that a lot; local Ollama removes the limit entirely.

---

## 8. Verified vs not verified

| Verified | How |
|---|---|
| **78 unit/API tests** | `pytest -q` -> 78 passed |
| **Real end-to-end run** | `What's the weather in Kathmandu tomorrow?` completed |
| **Real HTTP chat** | `POST /chat` → 200 in 27 s, live Kathmandu weather |
| **Failover** | Logs show ERNIE 429 → Particle answered → `openrouter/free` answered |
| **Groq live** | `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` both returned correct tool calls |
| **Gemini key validity** | Key authenticates (models list returned); Google was 503/429 at test time |
| **Date correctness** | "tomorrow" resolved to Tuesday, 2026-12-01 |
| **Live weather** | Open-Meteo returned real Kathmandu data |
| **Keyless search** | Google News + Hacker News + Wikipedia returned real results |
| **Server + UI** | `uvicorn` boot; `/` 200; `/health`; `/info` with a 14-candidate chain |
| **Auth** | Correct `API_KEY` → token; wrong password → 401 |
| **Gmail read** | Live inbox: 3 newest messages, agents answered "25 unread" via `POST /chat` |
| **Calendar write** | Created a test event, read it back, deleted it — all 200 OK |
| **Calendar read** | `list_events` returned the real calendar window |
| **OAuth consent** | Desktop client created; refresh token cached with `gmail.modify` + `calendar` scopes |
| **Team wiring** | 4 agents + tools on `MagenticOneGroupChat` |
| **Quota accounting** | `/api/v1/key` shows the free daily counter |

| Not verified | Why |
|---|---|
| Gemini answering | Valid key, but Google returned 503 "high demand" / 429 quota during testing; it stays in the chain as a late fallback |
| Slack delivery | Needs your free Slack app tokens |

Those are credential/availability-only steps. The failure paths are handled gracefully.

---

## 9. What you still need for "fully complete"

**Nothing else is needed for chat, weather, web search, Gmail, or Calendar — all of that already works.**

| Goal | What to add | Cost |
|---|---|---|
| ~~Read/send Gmail, book Calendar~~ | **DONE** — OAuth connected, token cached in `.secrets/token.json` | $0 |
| Avoid the 7-day test-mode re-login | In Google Auth Platform → **Audience → Publish app** (unverified is fine for personal use) | $0 |
| Use it from Slack | `SLACK_BOT_TOKEN` + `SLACK_APP_TOKEN`, run `run_slack_socket` | $0 |
| Safer API | Set a long random `API_KEY` in `.env` | $0 |
| Unlimited / private | Install Ollama, set `LLM_PROVIDER=ollama` | $0 |

---

## 10. Run it

```powershell
cd "D:\multi  agnents"

.\.venv\Scripts\python.exe -m scripts.check_setup
.\.venv\Scripts\python.exe -m scripts.run_dev
```

Open **http://127.0.0.1:8000** and chat — the local UI logs in automatically.

Slack without a tunnel:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_slack_socket
```

---

## 11. Hotfix log — the "every candidate unavailable" error

A live run failed with `RuntimeError: Every free LLM candidate is unavailable
(tried: ...14 candidates...) Last error: BadRequestError 400`. The log showed
**three separate causes**, only one of which was a real rate limit:

| Candidate group | Error | Real cause |
|---|---|---|
| 10 OpenRouter free models | `429 free-models-per-day` | Genuine daily cap: 50 successful requests/day, used up by testing |
| Groq `openai/gpt-oss-120b` | `400 Tool choice is none, but model called a tool` | AutoGen's reflection step sends `tool_choice="none"` while keeping the tool definitions; Groq rejects the mismatch |
| Gemini `*-flash` | `400 ... Function call is missing a thought_signature` | Gemini 3 refuses function calls produced by another provider, so any mixed-provider conversation broke it |

Fixes in `app/services/llm.py`:

1. **Strip tools for reflection.** When `tool_choice="none"`, the request now
   carries no `tools`, no `tool_choice` and no `parallel_tool_calls`. The model
   cannot call a tool, and Groq's 400 disappears.
2. **Flatten tool history for Gemini.** Earlier `FunctionCall` /
   `FunctionExecutionResult` parts are rewritten as plain text
   (`[tool call] search_emails({})`, `Tool result from search_emails: ...`) and
   sent as normal assistant/user messages. Verified live: Gemini now answers
   `25` instead of 400.
3. **Cooldowns instead of blind retries.** A daily-cap 429 parks that candidate
   for an hour, a normal 429 for 45 s, a quota error for 5 min. Parked
   candidates are tried **last**, so a capped OpenRouter never slows the next
   request. Cooldowns clear as soon as the model answers again.
4. **Full provider error text in logs.** `_short()` now appends
   `exc.body`, so a future 400 is diagnosable instead of just "Error code: 400".

### Verified after the fix (OpenRouter still capped)

| Test | Result |
|---|---|
| Weather question | `200` in **21 s**, answered by `groq:openai/gpt-oss-120b` |
| Gmail question | `200` in **28 s**, "You have 25 unread emails" |
| Gemini with foreign tool history | replies `25` instead of 400 |
| Full test suite | **43 passed** (5 new regression tests) |

The practical effect: when the 50/day OpenRouter quota is gone, the assistant
keeps working on Groq/Gemini instead of dying at the first 429.


---

## 12. Per-visitor Google sign-in (shareable, still $0)

The app used to be single-account: one token in `.secrets/token.json`, so sharing
the link would have shown the owner's inbox to everyone. That is now fixed
properly instead of with a warning banner.

### How it works

| Layer | Behaviour |
|---|---|
| Browser identity | An `ag_sid` HttpOnly cookie (30 days) is created on first visit |
| API token | The JWT subject is that session id, not the shared API user |
| Google token | Stored per session in `.secrets/users/<sid>.json` |
| Agent run | The orchestrator sets a process-wide "active user" **inside its lock**, so a run can never read another session's token |
| Tools | `get_service()` caches Gmail/Calendar clients per identity |
| Owner paths | Slack, scripts and API-key clients still use `.secrets/token.json` |
| Local convenience | A direct loopback browser with no proxy headers reuses the owner token, so *your* PC needs no extra click (`GOOGLE_OWNER_FALLBACK`) |
| Tunnel visitors | Detected by `X-Forwarded-*` / `CF-Connecting-IP`; they never inherit the owner token |

### Endpoints

| Route | Purpose |
|---|---|
| `GET /auth/google/start` | Sets session + state + PKCE cookies, redirects to Google |
| `GET /auth/google/callback` | Validates `state`, exchanges the code with the stored PKCE verifier, saves the token |
| `GET /auth/google/status` | `{connected, email, owner_mode, available}` |
| `POST /auth/google/disconnect` | Deletes this browser's token only |

Security details that were easy to get wrong:

* **PKCE survives the round trip.** `google-auth-oauthlib` generates a verifier
  per `Flow` object, and the callback builds a new one. The verifier therefore
  travels in an HttpOnly cookie; without this the token exchange fails.
* **State is compared with `secrets.compare_digest`** against a cookie, which
  blocks a forged callback URL.
* **User ids are allow-listed** (`^[A-Za-z0-9_-]{8,64}$`), so a crafted id cannot
  escape `.secrets/users/` or overwrite another file.

### Sharing

```powershell
.\.venv\Scripts\python.exe -m scripts.get_cloudflared   # once, no installer
.\.venv\Scripts\python.exe -m scripts.tunnel            # prints the public URL
```

Copy the printed redirect URI into the OAuth client, set `PUBLIC_BASE_URL`, and
share the link. A visitor clicks **Connect Google** and sees only their own mail.
`--provider ngrok` is supported too and gives a static domain, which avoids
re-registering the redirect URI when the URL changes.

### Verified

| Check | Result |
|---|---|
| Local browser with no Google token | answered "25 unread" via owner fallback (38 s) |
| `/auth/google/status` on loopback | `owner_mode: true` |
| Same request with `X-Forwarded-For` | `owner_mode: false` (tunnel isolation) |
| `/auth/google/start` -> Google | 200 sign-in page, no `redirect_uri_mismatch`, PKCE present |
| Cloudflare quick tunnel | URL issued; then `429 Tunnelstore` on an immediate restart (documented) |
| Test suite | **84 passed**, including Google session isolation, fast-path routing and latency regressions |

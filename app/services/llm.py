"""LLM provider layer: one switch, five providers, automatic free-tier failover.

Default is OpenRouter's free tier. Every provider is OpenAI-compatible, so
AutoGen's ``OpenAIChatCompletionClient`` drives all of them.

Failover is the important part: free tiers return HTTP 429 when they are busy
or when the daily request cap is reached. Instead of failing the whole agent
run, the client walks an ordered chain of candidates:

    primary provider/model
      -> other models from the same provider (OpenRouter free models)
      -> other free providers that have a key (Gemini, Groq)
      -> Ollama (local, opt-in)
      -> OpenAI (paid, only if a key is configured)

Magentic-One is always driven in text-JSON mode, because that is the one path
every free provider supports. The orchestrator extracts the ledger itself.

    LLM_PROVIDER = openrouter | gemini | groq | ollama | openai
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

import openai
from autogen_core.models import ChatCompletionClient, CreateResult, ModelInfo, RequestUsage
from autogen_ext.models.openai import OpenAIChatCompletionClient

from app.config import BASE_DIR, settings

logger = logging.getLogger(__name__)

# Parked providers survive a restart: otherwise every server start pays the full
# cost of rediscovering that OpenRouter's daily free pool is empty.
_COOLDOWN_FILE = BASE_DIR / ".cache" / "llm_cooldowns.json"


def _load_cooldowns() -> dict[str, float]:
    """Read persisted park times (wall clock) back as monotonic deadlines."""
    try:
        raw = json.loads(_COOLDOWN_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    now_mono, now_wall = time.monotonic(), time.time()
    out: dict[str, float] = {}
    for label, until_wall in raw.items():
        remaining = float(until_wall) - now_wall
        if 0 < remaining <= 86400:
            out[label] = now_mono + remaining
    return out


def _save_cooldowns(cooldowns: dict[str, float]) -> None:
    try:
        now_mono, now_wall = time.monotonic(), time.time()
        data = {
            label: round(now_wall + (until - now_mono), 1)
            for label, until in cooldowns.items()
            if until > now_mono
        }
        _COOLDOWN_FILE.parent.mkdir(parents=True, exist_ok=True)
        _COOLDOWN_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:  # pragma: no cover - best effort cache
        logger.debug("Could not persist LLM cooldowns", exc_info=True)


# --------------------------------------------------------------------------- #
#  Pacing + retry wrapper for a single provider/model
# --------------------------------------------------------------------------- #
def _flatten_tool_history(messages: list[Any]) -> list[Any]:
    """Rewrite tool calls/results as plain text.

    Google's Gemini 3 models reject any conversation that contains function
    calls they did not produce themselves ("Function call is missing a
    thought_signature"), which happens whenever an earlier turn ran on
    OpenRouter or Groq. Flattening keeps the information but removes the
    function-call parts, so Gemini can still answer the reflection step.
    """
    from autogen_core.models import (
        AssistantMessage,
        FunctionExecutionResultMessage,
        UserMessage,
    )

    names: dict[str, str] = {}
    out: list[Any] = []
    for msg in messages:
        if isinstance(msg, AssistantMessage) and not isinstance(msg.content, str):
            parts = [f"[tool call] {call.name}({call.arguments})" for call in msg.content]
            for call in msg.content:
                names[call.id] = call.name
            text = "\n".join(parts) or "[tool call]"
            out.append(AssistantMessage(content=text, source=msg.source))
        elif isinstance(msg, FunctionExecutionResultMessage):
            blocks = []
            for res in msg.content:
                name = names.get(res.call_id) or res.name or "tool"
                label = "Tool error" if res.is_error else "Tool result"
                blocks.append(f"{label} from {name}: {res.content}")
            out.append(UserMessage(content="\n\n".join(blocks), source="tool"))
        else:
            out.append(msg)
    return out


class ThrottledOpenAIChatCompletionClient(OpenAIChatCompletionClient):
    """OpenAI-compatible client with client-side pacing and request sanitising.

    Free tiers reject bursts (HTTP 429). Magentic-One fires several calls per
    task, so we space requests out. In failover mode this client does *not*
    retry for long: a 429 bubbles up so the failover layer can try the next
    candidate immediately.

    Two compatibility fixes live here:

    * ``tool_choice="none"`` (AutoGen's reflection step) is turned into "send no
      tools at all". Groq answers a bare ``tool_choice=none`` with HTTP 400
      ("Tool choice is none, but model called a tool") when the model ignores it.
    * ``flatten_tools`` rewrites earlier tool calls as text for Gemini, which
      refuses function calls it did not generate.
    """

    def __init__(
        self,
        *,
        min_interval: float = 0.0,
        rate_limit_retries: int = 0,
        flatten_tools: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._min_interval = float(min_interval)
        self._rate_limit_retries = max(0, int(rate_limit_retries))
        self._flatten_tools = flatten_tools
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def _wait_turn(self) -> None:
        if self._min_interval <= 0:
            return
        async with self._lock:
            wait = self._last_call + self._min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    def _prepare(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        """Return (args, kwargs) that every candidate provider will accept."""
        args_list = list(args)
        kwargs = dict(kwargs)

        slot: int | None = None
        messages: Any = kwargs.get("messages")
        if messages is None and args_list:
            messages = args_list[0]
            slot = 0

        if messages is not None and self._flatten_tools:
            messages = _flatten_tool_history(list(messages))

        # Reflection step: no tools are wanted, so declare none instead of
        # sending tool_choice="none" (Groq 400s on that combination).
        if kwargs.get("tool_choice") == "none":
            kwargs.pop("tool_choice", None)
            kwargs.pop("tools", None)
            kwargs.pop("parallel_tool_calls", None)

        if messages is not None:
            if slot is None:
                kwargs["messages"] = messages
            else:
                args_list[slot] = messages
        return args_list, kwargs

    async def create(self, *args: Any, **kwargs: Any) -> CreateResult:  # type: ignore[override]
        delay = 4.0
        clean_args, clean_kwargs = self._prepare(args, kwargs)
        for attempt in range(self._rate_limit_retries + 1):
            await self._wait_turn()
            try:
                return await super().create(*clean_args, **clean_kwargs)
            except (openai.RateLimitError, openai.APIConnectionError) as exc:
                if attempt >= self._rate_limit_retries:
                    raise
                logger.warning(
                    "Provider throttled (%s). Retry %d/%d in %.0fs",
                    type(exc).__name__,
                    attempt + 1,
                    self._rate_limit_retries,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 1.8, 30.0)
        raise RuntimeError("unreachable")

    async def create_stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator:  # type: ignore[override]
        await self._wait_turn()
        clean_args, clean_kwargs = self._prepare(args, kwargs)
        async for chunk in super().create_stream(*clean_args, **clean_kwargs):
            yield chunk


# --------------------------------------------------------------------------- #
#  Failover client: one logical model client, many providers behind it
# --------------------------------------------------------------------------- #
_FAILOVER_STATUS = {400, 402, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504}


def _is_failover_error(exc: BaseException) -> bool:
    """True when another candidate could plausibly succeed."""
    if isinstance(
        exc,
        (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        # Auth failures will fail everywhere; do not waste time on them.
        return exc.status_code in _FAILOVER_STATUS
    return isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError))


def _short(exc: BaseException, limit: int = 220) -> str:
    text = str(exc)
    body = getattr(exc, "body", None)
    if body:
        body_text = str(body)
        if body_text not in text:
            text = f"{text} | {body_text}"
    text = text.replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


# A daily cap will not clear in seconds, so park that candidate for a while
# instead of retrying it on every single model call.
_DAILY_HINTS = ("per-day", "per day", "daily", "per_day", "free-models-per-day")
# Retrying these wastes a full request every turn and cannot succeed from this
# host, so park the candidate for hours instead of seconds.
_PERMANENT_HINTS = (
    "user location is not supported",
    "tool_use_failed",
    "tool choice is none",
    "model_decommissioned",
    "does not support tools",
)


def _is_rate_limit(exc: BaseException) -> bool:
    blob = f"{exc} {getattr(exc, 'body', '')}".lower()
    return (
        isinstance(exc, openai.RateLimitError)
        or "429" in blob
        or "rate limit" in blob
        or "quota" in blob
    )


def _retry_after(exc: BaseException) -> float:
    """Seconds the provider asked us to wait, when it said so."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return 0.0
    try:
        value = headers.get("retry-after") or headers.get("x-ratelimit-reset-requests")
    except Exception:  # pragma: no cover - defensive
        return 0.0
    if not value:
        return 0.0
    try:
        return max(0.0, float(str(value).rstrip("s")))
    except ValueError:
        return 0.0


def _cooldown_seconds(exc: BaseException) -> float:
    blob = f"{exc} {getattr(exc, 'body', '')}".lower()
    if any(hint in blob for hint in _PERMANENT_HINTS):
        return 21600.0
    if any(hint in blob for hint in _DAILY_HINTS):
        # A per-day cap resets on Google/OpenRouter's schedule, not in an hour.
        return 21600.0
    if "quota" in blob:
        return 300.0
    if isinstance(exc, openai.RateLimitError) or "429" in blob or "rate limit" in blob:
        return 45.0
    return 0.0


class AllProvidersUnavailable(RuntimeError):
    """Every free provider failed. Its message is safe to show the user."""


class FailoverChatCompletionClient(ChatCompletionClient):
    """A ChatCompletionClient that fails over across providers and models.

    ``model_info`` is the conservative intersection of all candidates:
    tool calling on, JSON/structured output off. That forces Magentic-One's
    text-JSON path, which works with every free provider.
    """

    def __init__(
        self,
        candidates: list[tuple[str, OpenAIChatCompletionClient]],
        *,
        rounds: int = 2,
        backoff: float = 8.0,
    ) -> None:
        super().__init__()
        if not candidates:
            raise ValueError("FailoverChatCompletionClient needs at least one candidate")
        self._candidates = candidates
        self._rounds = max(1, int(rounds))
        self._backoff = max(0.0, float(backoff))
        self._last_used: str | None = None
        self._cooldown: dict[str, float] = _load_cooldowns()
        self._info: ModelInfo = ModelInfo(
            vision=False,
            function_calling=True,
            json_output=False,
            family="unknown",
            structured_output=False,
        )

    # ---------------------------------------------------------- capabilities
    @property
    def model_info(self) -> ModelInfo:
        return self._info

    @property
    def capabilities(self) -> ModelInfo:  # deprecated but abstract
        return self._info

    @property
    def last_used(self) -> str | None:
        return self._last_used

    def _add_usage(self) -> RequestUsage:
        prompt = 0
        completion = 0
        for _, client in self._candidates:
            try:
                usage = client.total_usage()
            except Exception:  # pragma: no cover - defensive
                continue
            prompt += getattr(usage, "prompt_tokens", 0) or 0
            completion += getattr(usage, "completion_tokens", 0) or 0
        return RequestUsage(prompt_tokens=prompt, completion_tokens=completion)

    def actual_usage(self) -> RequestUsage:
        return self._add_usage()

    def total_usage(self) -> RequestUsage:
        return self._add_usage()

    def count_tokens(self, messages: Any, *, tools: Any = ()) -> int:
        return self._candidates[0][1].count_tokens(messages, tools=tools)

    def remaining_tokens(self, messages: Any, *, tools: Any = ()) -> int:
        return self._candidates[0][1].remaining_tokens(messages, tools=tools)

    async def close(self) -> None:
        for _, client in self._candidates:
            try:
                await client.close()
            except Exception:  # pragma: no cover - best effort
                logger.debug("Error closing failover candidate", exc_info=True)

    # ----------------------------------------------------------------- create
    def _note_success(self, label: str) -> None:
        if self._cooldown.pop(label, None) is not None:
            _save_cooldowns(self._cooldown)
        if self._last_used != label:
            logger.info("LLM answered via %s", label)
            self._last_used = label

    def _ordered(self) -> list[tuple[str, OpenAIChatCompletionClient]]:
        """Healthy candidates first; cooling-down ones only as a last resort.

        The provider that answered last time goes to the front: free tiers rate
        limit per model, so re-probing a model that just returned 429 on every
        call adds tens of seconds to each reply.
        """
        now = time.monotonic()
        fresh: list[tuple[str, OpenAIChatCompletionClient]] = []
        parked: list[tuple[str, OpenAIChatCompletionClient]] = []
        for item in self._candidates:
            if self._cooldown.get(item[0], 0.0) > now:
                parked.append(item)
            else:
                fresh.append(item)
        if self._last_used:
            for index, item in enumerate(fresh):
                if item[0] == self._last_used and index:
                    fresh.insert(0, fresh.pop(index))
                    break
        if parked:
            logger.debug("Parking %d rate-limited candidate(s)", len(parked))
        return fresh + parked

    async def create(self, *args: Any, **kwargs: Any) -> CreateResult:  # type: ignore[override]
        errors: list[tuple[str, BaseException]] = []
        for round_no in range(self._rounds):
            round_errors: list[BaseException] = []
            for label, client in self._ordered():
                try:
                    result = await client.create(*args, **kwargs)
                    if _has_unparsed_tool_call(result):
                        logger.warning(
                            "LLM candidate %s printed a tool call as text; trying next", label
                        )
                        errors.append((label, RuntimeError("unparsed tool call")))
                        round_errors.append(RuntimeError("unparsed tool call"))
                        continue
                    if _is_empty_reply(result):
                        logger.warning(
                            "LLM candidate %s returned an empty reply; trying next", label
                        )
                        errors.append((label, RuntimeError("empty reply")))
                        round_errors.append(RuntimeError("empty reply"))
                        continue
                    self._note_success(label)
                    return result
                except Exception as exc:  # noqa: BLE001 - classified below
                    if not _is_failover_error(exc):
                        raise
                    errors.append((label, exc))
                    round_errors.append(exc)
                    cooldown = _cooldown_seconds(exc)
                    if cooldown:
                        self._cooldown[label] = time.monotonic() + cooldown
                        _save_cooldowns(self._cooldown)
                    logger.warning(
                        "LLM candidate %s failed (%s: %s); trying next",
                        label,
                        type(exc).__name__,
                        _short(exc),
                    )
            if round_no + 1 < self._rounds:
                if not self._worth_retrying(round_errors):
                    break
                wait = self._pause_before_retry(round_no, round_errors)
                logger.warning(
                    "All %d LLM candidates failed; retrying the chain in %.0fs",
                    len(self._candidates),
                    wait,
                )
                await asyncio.sleep(wait)
        raise AllProvidersUnavailable(_all_failed_message(errors))

    @staticmethod
    def _worth_retrying(round_errors: list[BaseException]) -> bool:
        """A quota that resets tomorrow will not clear inside this request.

        Waiting and re-walking the chain only adds ~40s to the reply and burns
        more of the free quota, so give up immediately and let the user know.
        """
        if not round_errors:
            return False
        return any(_cooldown_seconds(exc) <= 45.0 for exc in round_errors)

    def _pause_before_retry(self, round_no: int, round_errors: list[BaseException]) -> float:
        """Free tiers cap tokens/requests per minute; a 1s retry cannot recover.

        When every failure was a 429/quota error, wait long enough for the
        minute window to slide, using the providers' own Retry-After when given.
        """
        wait = self._backoff * (round_no + 1)
        if round_errors and all(_is_rate_limit(exc) for exc in round_errors):
            suggested = max((_retry_after(exc) for exc in round_errors), default=0.0)
            wait = max(wait, suggested, 20.0 + 5.0 * round_no)
        return min(wait, 45.0)

    async def create_stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator:  # type: ignore[override]
        errors: list[tuple[str, BaseException]] = []
        for label, client in self._ordered():
            try:
                stream = client.create_stream(*args, **kwargs)
                first = await stream.__anext__()
            except StopAsyncIteration:
                return
            except Exception as exc:  # noqa: BLE001
                if not _is_failover_error(exc):
                    raise
                errors.append((label, exc))
                cooldown = _cooldown_seconds(exc)
                if cooldown:
                    self._cooldown[label] = time.monotonic() + cooldown
                logger.warning(
                    "LLM stream %s failed before first chunk (%s: %s); trying next",
                    label,
                    type(exc).__name__,
                    _short(exc),
                )
                continue
            self._note_success(label)
            yield first
            async for chunk in stream:
                yield chunk
            return
        raise AllProvidersUnavailable(_all_failed_message(errors))


_TAGGED_TOOL_CALLS = ("<tool_call>", "<|tool_call|>", "<function=")


def _has_unparsed_tool_call(result: Any) -> bool:
    """Some free models print the call as text instead of a real tool call."""
    content = getattr(result, "content", None)
    if isinstance(content, str):
        return any(tag in content for tag in _TAGGED_TOOL_CALLS)
    for part in content or []:
        text = getattr(part, "text", None)
        if isinstance(text, str) and any(tag in text for tag in _TAGGED_TOOL_CALLS):
            return True
    return False


def _is_empty_reply(result: Any) -> bool:
    """True for a completion with no text and no tool call.

    A weak free model occasionally returns nothing at all. Accepting it shows
    the user "No textual answer was produced", so treat it as a bad candidate
    and let failover try the next provider.
    """
    if not hasattr(result, "content"):
        return False
    content = result.content
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, (list, tuple)):
        return len(content) == 0
    return content is None


def _all_failed_message(errors: list[tuple[str, BaseException]]) -> str:
    """User-facing text when every free provider failed.

    Provider names, org ids and quota numbers belong in the logs, not in the
    chat - visitors should only see plain words and a way forward.
    """
    tried = ", ".join(dict.fromkeys(label for label, _ in errors)) or "none"
    last = errors[-1][1] if errors else None
    if last is not None:
        logger.warning(
            "All LLM candidates failed | tried=%s | last=%s: %s",
            tried,
            type(last).__name__,
            _short(last),
        )
    return (
        "All free model providers are busy or have hit their rate limit right now, "
        "so I could not finish that answer. Please try again in a few minutes. "
        "If this keeps happening, add another free Gemini or Groq API key so failover "
        "has somewhere to go."
    )


# --------------------------------------------------------------------------- #
#  Provider registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProviderSpec:
    key: str
    label: str
    base_url: str | None
    api_key_setting: str  # attribute name on Settings ("" = no key needed)
    default_model: str
    models: tuple[str, ...] = field(default_factory=tuple)
    vision: bool = False
    function_calling: bool = True
    json_output: bool = True
    structured_output: bool = True
    free: bool = True
    how_to_get: str = ""


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        key="gemini",
        label="Google Gemini (free tier)",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_setting="gemini_api_key",
        default_model="gemini-flash-lite-latest",
        models=(
            # Verified live: replies and calls tools correctly.
            "gemini-flash-lite-latest",
            # These are valid but were returning 503 "high demand" during
            # testing; kept as later Gemini fallbacks.
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-flash-latest",
            "gemini-3.6-flash",
        ),
        vision=True,
        free=True,
        how_to_get="https://aistudio.google.com/apikey  (free, no card)",
    ),
    "groq": ProviderSpec(
        key="groq",
        label="Groq (free tier, fastest)",
        base_url="https://api.groq.com/openai/v1",
        api_key_setting="groq_api_key",
        default_model="openai/gpt-oss-120b",
        models=(
            # Verified live: both call tools correctly.
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b",
            # Separate free per-model token bucket; keeps the chain alive when
            # the gpt-oss buckets are exhausted.
            "llama-3.3-70b-versatile",
        ),
        vision=False,
        free=True,
        how_to_get="https://console.groq.com/keys  (free, no card)",
    ),
    "openrouter": ProviderSpec(
        key="openrouter",
        label="OpenRouter (free ':free' models)",
        base_url="https://openrouter.ai/api/v1",
        api_key_setting="openrouter_api_key",
        # Chosen from the live catalog: 280B MoE, Flash-tier latency,
        # explicit agentic training, tool calling.
        default_model="baidu/ernie-5.5-flash-preview:free",
        models=(
            # Verified against https://openrouter.ai/api/v1/models (free list).
            # Ordered roughly by agentic quality + speed for Magentic-One.
            "baidu/ernie-5.5-flash-preview:free",        # default: 280B MoE, fast, agentic
            "particle-ai/particle-1:free",               # 1M ctx, tools + structured output
            "openrouter/free",                           # auto-router across free models
            "nvidia/nemotron-3.5-super-vl:free",         # 1M ctx, tools + structured output
            "nvidia/nemotron-3-ultra-550b-a55b:free",    # strongest raw reasoning
            "nvidia/nemotron-3.5-lightning:free",        # fastest
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
            "recursive/flint-v1.0:free",
            "liquid/lfm-3-1.7b:free",                    # tiny last-resort
        ),
        vision=False,
        free=True,
        how_to_get="https://openrouter.ai/keys  (free, no card; pick a ':free' model)",
    ),
    "ollama": ProviderSpec(
        key="ollama",
        label="Ollama (100% local, no account)",
        base_url="http://localhost:11434/v1",
        api_key_setting="",
        default_model="qwen2.5:7b",
        models=("qwen2.5:7b", "llama3.1:8b", "mistral-nemo"),
        vision=False,
        function_calling=True,
        json_output=True,
        free=True,
        how_to_get="https://ollama.com/download  then:  ollama pull qwen2.5:7b",
    ),
    "openai": ProviderSpec(
        key="openai",
        label="OpenAI (PAID)",
        base_url=None,
        api_key_setting="openai_api_key",
        default_model="gpt-4o",
        models=("gpt-4o", "gpt-4o-mini"),
        vision=True,
        free=False,
        how_to_get="https://platform.openai.com/api-keys  (billed per token)",
    ),
}


def get_provider() -> ProviderSpec:
    key = (settings.llm_provider or "openrouter").strip().lower()
    if key not in PROVIDERS:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER={key!r}. Choose one of: {', '.join(PROVIDERS)}"
        )
    return PROVIDERS[key]


def get_api_key(spec: ProviderSpec) -> str:
    if spec.key == "ollama":
        return "ollama"  # Ollama ignores the key but the SDK requires one
    value = getattr(settings, spec.api_key_setting, "") if spec.api_key_setting else ""
    return value or ""


def get_model_name(spec: ProviderSpec) -> str:
    model = (settings.llm_model or "").strip()
    if not model:
        return spec.default_model
    # Common mistake: switching LLM_PROVIDER but leaving an OpenRouter model.
    if spec.key != "openrouter" and model.endswith(":free"):
        logger.warning(
            "LLM_MODEL=%s is an OpenRouter free model but provider is %s; "
            "using %s instead.",
            model,
            spec.key,
            spec.default_model,
        )
        return spec.default_model
    return model


# OpenRouter free providers reject json_schema (Pydantic `parse`) calls, so
# Magentic-One is driven in text-JSON mode. The failover client enforces the
# conservative intersection for multi-provider chains.
def _supports_json(spec: ProviderSpec, model: str) -> bool:
    if spec.key == "openrouter":
        return False
    return spec.json_output


def _effective_min_interval(spec: ProviderSpec) -> float:
    """Spacing between LLM calls. -1 = auto (per-provider free-tier limits)."""
    if settings.llm_min_interval >= 0:
        return settings.llm_min_interval
    # Groq tolerates far higher request rates than the OpenRouter free pool, and
    # Gemini's free tier is 15 RPM. A single 3.5s floor for every provider made
    # every multi-call turn needlessly slow.
    return PROVIDER_PACE.get(spec.key, 3.0 if spec.free else 0.0)


PROVIDER_PACE: dict[str, float] = {
    "groq": 1.5,
    "gemini": 4.0,
    "openrouter": 3.0,
    "ollama": 0.0,
    "openai": 0.0,
}


# Order in which extra free providers are appended to the failover chain.
# Groq first: it is the fastest and was verified with live tool calls.
FREE_FAILOVER_ORDER = ("groq", "gemini", "openrouter", "ollama")


def _candidate_specs() -> list[tuple[ProviderSpec, str]]:
    """Ordered (provider, model) chain used for automatic failover."""
    primary = get_provider()
    primary_model = get_model_name(primary)
    chain: list[tuple[ProviderSpec, str]] = [(primary, primary_model)]
    if not settings.llm_failover:
        return chain

    # 1) Other models from the same provider. Helps with per-model 429s,
    #    provider-side outages, and models that reject tool calls.
    for model in primary.models:
        if model != primary_model:
            chain.append((primary, model))

    # 2) Other free providers that actually have credentials. Two models each,
    #    so one overloaded model does not end the chain.
    for key in FREE_FAILOVER_ORDER:
        spec = PROVIDERS[key]
        if key == primary.key or not spec.free:
            continue
        if spec.key == "ollama":
            if settings.llm_include_ollama:
                chain.append((spec, spec.default_model))
            continue
        if not get_api_key(spec):
            continue
        chain.append((spec, spec.default_model))
        for model in spec.models:
            if model != spec.default_model:
                chain.append((spec, model))
                break

    # 3) Paid OpenAI, only if a key is configured (never automatic spend).
    if primary.key != "openai" and settings.openai_api_key:
        chain.append((PROVIDERS["openai"], PROVIDERS["openai"].default_model))
    return chain


def _build_client(
    spec: ProviderSpec,
    model: str,
    *,
    min_interval: float,
    retries: int,
) -> OpenAIChatCompletionClient:
    api_key = get_api_key(spec)
    base_url = settings.ollama_base_url if spec.key == "ollama" else spec.base_url
    json_ok = _supports_json(spec, model)
    kwargs: dict = {
        "model": model,
        "api_key": api_key,
        "model_info": ModelInfo(
            vision=spec.vision,
            function_calling=spec.function_calling,
            json_output=json_ok,
            family="unknown",
            structured_output=json_ok and spec.structured_output,
        ),
        "timeout": 120.0,
        # Retries are owned by the failover layer when it is active.
        "max_retries": 0,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if spec.key == "openrouter":
        kwargs["default_headers"] = {
            "HTTP-Referer": settings.openrouter_referer,
            "X-Title": "AutoGen Personal Assistant",
        }

    logger.info(
        "LLM candidate %s | model=%s | base_url=%s | json_mode=%s | min_interval=%.1fs",
        spec.label,
        model,
        base_url or "openai-default",
        json_ok,
        min_interval,
    )
    return ThrottledOpenAIChatCompletionClient(
        min_interval=min_interval,
        rate_limit_retries=retries,
        flatten_tools=spec.key == "gemini",
        **kwargs,
    )


def create_model_client() -> ChatCompletionClient:
    """Build the AutoGen model client, with failover when possible."""
    spec = get_provider()
    if not get_api_key(spec):
        raise RuntimeError(
            f"{spec.label} is selected but {spec.api_key_setting.upper()} is not set.\n"
            f"Get a free key: {spec.how_to_get}\n"
            f"Then put it in .env, or switch LLM_PROVIDER (free options: "
            f"{', '.join(k for k, v in PROVIDERS.items() if v.free)})."
        )

    pairs = _candidate_specs()
    multi = settings.llm_failover and len(pairs) > 1
    seen: set[tuple[str, str, str | None]] = set()
    candidates: list[tuple[str, OpenAIChatCompletionClient]] = []
    for candidate_spec, candidate_model in pairs:
        identity = (
            candidate_spec.key,
            candidate_model,
            settings.ollama_base_url
            if candidate_spec.key == "ollama"
            else candidate_spec.base_url,
        )
        if identity in seen:
            continue
        seen.add(identity)
        candidates.append(
            (
                f"{candidate_spec.key}:{candidate_model}",
                _build_client(
                    candidate_spec,
                    candidate_model,
                    min_interval=_effective_min_interval(candidate_spec),
                    retries=0 if multi else settings.llm_rate_limit_retries,
                ),
            )
        )

    if len(candidates) == 1:
        return candidates[0][1]

    logger.info(
        "Failover chain (%d candidates): %s",
        len(candidates),
        " -> ".join(label for label, _ in candidates),
    )
    return FailoverChatCompletionClient(
        candidates,
        rounds=settings.llm_failover_rounds,
        backoff=settings.llm_failover_backoff,
    )


def provider_summary() -> dict:
    spec = get_provider()
    chain = _candidate_specs()
    return {
        "provider": spec.key,
        "label": spec.label,
        "model": get_model_name(spec),
        "free": spec.free,
        "configured": bool(get_api_key(spec)),
        "how_to_get": spec.how_to_get,
        "failover": bool(settings.llm_failover),
        "candidates": [f"{s.key}:{m}" for s, m in chain],
        "alternatives": {
            k: {"label": v.label, "model": v.default_model, "free": v.free}
            for k, v in PROVIDERS.items()
            if k != spec.key
        },
    }

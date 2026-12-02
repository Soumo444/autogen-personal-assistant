"""The orchestrator: agent lifecycle, MagenticOneGroupChat wiring, execution.

`PersonalAssistantOrchestrator` owns the whole agent layer so the API and Slack
layers never touch AutoGen directly. It is created once per process.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage, TextMessage
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_core.tools import FunctionTool

from app.agents import prompts
from app.config import settings
from app.services.logging_service import agent_logger
from app.services import google_auth
from app.tools import calendar_tools, email_tools, search_tools, weather_tools

logger = logging.getLogger(__name__)


def _now_line() -> str:
    """A factual date/time line.

    LLMs do not have a clock, so they otherwise guess the date from training
    data (which is how a request for "tomorrow" can resolve to the wrong month).
    """
    tz_name = (settings.default_timezone or "UTC").strip() or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")
        tz_name = "UTC"
    now = datetime.now(tz)
    offset = now.strftime("%z")
    offset = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset
    return (
        f"Current date and time: {now.strftime('%A, %d %B %Y, %H:%M')} "
        f"({tz_name}, UTC{offset}). Today is {now.strftime('%Y-%m-%d')}. "
        "Resolve every relative date (today, tomorrow, next Monday) against this."
    )


_UNPARSED_CALL = re.compile(r"<tool_call>|<\|tool_call\|>|<function=")
_HARMONY_NOISE = re.compile(r"<\|[a-z_]+\|>|</think\s*>?")


def clean_model_text(text: str) -> str:
    """Remove harmony/reasoning scaffolding that free models sometimes emit."""
    return _HARMONY_NOISE.sub("", text or "").strip()


_DOMAIN_WORDS: dict[str, tuple[str, ...]] = {
    "email": ("email", "gmail", "inbox", "mailbox", "unread", "sender", "attachment"),
    "calendar": ("calendar", "meeting", "appointment", "schedule", "free slot", "my events"),
    "weather": ("weather", "forecast", "temperature", "rain", "humidity", "wind speed"),
    "search": ("github", "search the web", "news", "latest", "price", "who won", "wikipedia"),
}


def _direct_profile(task: str) -> str:
    """Attach only the tools a request needs, to stay inside free token caps.

    Ambiguous requests (e.g. "email me the weather") keep the full toolset.
    """
    lowered = task.lower()
    hits = [name for name, words in _DOMAIN_WORDS.items() if any(w in lowered for w in words)]
    if not hits:
        return "all"
    # "latest email from X" also looks like a search, but the mailbox is the
    # point. Weather/calendar stay combined because they are often an action on
    # top of a mail request.
    if "email" in hits and not ({"weather", "calendar"} & set(hits)):
        return "email"
    return hits[0] if len(hits) == 1 else "all"


class PersonalAssistantOrchestrator:
    """Builds the four specialist agents and runs them under Magentic-One."""

    def __init__(self) -> None:
        self._model_client = None
        self._team: MagenticOneGroupChat | None = None
        self._direct: AssistantAgent | None = None
        self._lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._history: dict[str, list[tuple[str, str]]] = {}

    # ------------------------------------------------------------------ setup
    def _create_model_client(self):
        from app.services.llm import create_model_client

        return create_model_client()

    def _agent(self, name: str, description: str, prompt: str, tools: list[FunctionTool]) -> AssistantAgent:
        return AssistantAgent(
            name=name,
            description=description,
            system_message=f"{prompt}\n\n{_now_line()}",
            model_client=self._model_client,
            tools=tools,
            reflect_on_tool_use=True,
            max_tool_iterations=5,
        )

    def _tool_sets(self):
        gmail_tools = [
            FunctionTool(email_tools.search_emails, description="Search the mailbox and list matching emails."),
            FunctionTool(email_tools.read_email, description="Read one email in full by message id."),
            FunctionTool(email_tools.send_email, description="Send an email to one or more recipients."),
        ]
        calendar_tools_set = [
            FunctionTool(calendar_tools.list_events, description="List calendar events in a time window."),
            FunctionTool(calendar_tools.create_event, description="Create a calendar event and invite attendees."),
            FunctionTool(calendar_tools.find_free_slots, description="Find free gaps in a day's calendar."),
        ]
        weather_tools_set = [
            FunctionTool(weather_tools.get_weather, description="Get current weather and forecast for a city."),
        ]
        search_tools_set = [
            FunctionTool(search_tools.search_web, description="Search the live web and return cited results."),
            FunctionTool(
                search_tools.lookup_github,
                description=(
                    "Look up a GitHub user or repository (stars, forks, description, last update, "
                    "repo list). Use for any GitHub URL, username or 'my repos' question."
                ),
            ),
        ]
        return gmail_tools, calendar_tools_set, weather_tools_set, search_tools_set

    def build_agents(self) -> list[AssistantAgent]:
        gmail_tools, cal_tools, w_tools, s_tools = self._tool_sets()

        gmail_agent = self._agent(
            "GmailAgent",
            prompts.GMAIL_DESCRIPTION,
            prompts.GMAIL_PROMPT,
            gmail_tools,
        )

        calendar_agent = self._agent(
            "CalendarAgent",
            prompts.CALENDAR_DESCRIPTION,
            prompts.CALENDAR_PROMPT,
            cal_tools,
        )

        weather_agent = self._agent(
            "WeatherAgent",
            prompts.WEATHER_DESCRIPTION,
            prompts.WEATHER_PROMPT,
            w_tools,
        )

        search_agent = self._agent(
            "SearchAgent",
            prompts.SEARCH_DESCRIPTION,
            prompts.SEARCH_PROMPT,
            s_tools,
        )

        return [gmail_agent, calendar_agent, weather_agent, search_agent]

    def build_direct(self, profile: str = "all") -> AssistantAgent:
        """One agent with the tools this kind of request needs.

        Fewer attached tools means a smaller prompt, which matters on free tiers
        that cap tokens per minute.
        """
        gmail_tools, cal_tools, w_tools, s_tools = self._tool_sets()
        pools = {
            "email": gmail_tools,
            "calendar": cal_tools,
            "weather": w_tools,
            "search": s_tools,
        }
        tools = pools.get(profile) or gmail_tools + cal_tools + w_tools + s_tools
        return self._agent(
            "PersonalAssistant",
            f"Handles a single request directly ({profile} tools).",
            prompts.DIRECT_PROMPT,
            tools,
        )

    async def start(self) -> None:
        """Idempotent lazy start: builds the model client and the team."""
        if self._team is not None:
            return
        async with self._start_lock:
            if self._team is not None:
                return
            self._model_client = self._create_model_client()
            agents = self.build_agents()
            self._direct = self.build_direct()
            self._team = MagenticOneGroupChat(
                participants=agents,
                model_client=self._model_client,
                max_turns=settings.max_turns,
                max_stalls=settings.max_stalls,
                final_answer_prompt=prompts.FINAL_ANSWER_PROMPT,
                termination_condition=TextMentionTermination("TERMINATE"),
            )
            logger.info("Orchestrator ready with agents: %s", ", ".join(a.name for a in agents))

    async def stop(self) -> None:
        if self._model_client is not None:
            try:
                await self._model_client.close()
            except Exception:  # pragma: no cover - best effort shutdown
                logger.exception("Error closing model client")
        self._team = None
        self._direct = None
        self._model_client = None
        logger.info("Orchestrator stopped")

    # ------------------------------------------------------------------- run
    # Words that mean "several dependent steps". Those keep the full
    # Magentic-One planner; everything else takes the one-agent fast path.
    _SEQUENTIAL = re.compile(
        r"\b(then|after that|afterwards|followed by|also|both|finally|step by step)\b",
        re.IGNORECASE,
    )

    def _use_fast_path(self, task: str) -> bool:
        if not settings.agent_fast_path or self._direct is None:
            return False
        if len(task) > settings.fast_path_max_chars:
            return False
        if task.count("\n") > 3 or task.count("?") > 1:
            return False
        return self._SEQUENTIAL.search(task) is None

    def _with_history(self, task: str, session_id: str) -> str:
        history = self._history.get(session_id, [])
        if not history:
            return task
        # Keep this short: free tiers cap tokens per minute, and a long recap
        # can cost more than the actual question.
        recent = "\n".join(
            f"User: {u[:300]}\nAssistant: {a[:500]}" for u, a in history[-2:]
        )
        return f"Recent conversation in this thread:\n{recent}\n\nNew request: {task}"

    def _task_with_context(self, task: str, session_id: str) -> str:
        # The date line is part of the task, not just the agent prompts, so
        # Magentic-One's orchestrator also plans against the real date.
        return f"{_now_line()}\n\n{self._with_history(task, session_id)}"

    def _remember(self, session_id: str, task: str, answer: str) -> None:
        history = self._history.setdefault(session_id, [])
        history.append((task[:300], answer[:500]))
        del history[:-2]

    async def _consume(self, task: str, session_id: str) -> TaskResult | None:
        assert self._team is not None
        result: TaskResult | None = None
        async for message in self._team.run_stream(task=task):
            if isinstance(message, TaskResult):
                result = message
                continue
            self._log(message, session_id)
        return result

    def _log(self, message: BaseAgentEvent | BaseChatMessage, session_id: str) -> None:
        source = getattr(message, "source", "unknown")
        content = getattr(message, "content", "")
        if isinstance(content, list):
            content = str(content)
        agent_logger.event(session_id, source, str(content)[:4000], kind=type(message).__name__)
        logger.debug("[%s] %s: %s", session_id, source, str(content)[:300])

    @staticmethod
    def _final_text(result: TaskResult | None) -> str:
        if result is None:
            return "The agents finished without producing a result."
        skipped_noise = False
        for message in reversed(result.messages):
            if isinstance(message, TextMessage) and message.source != "user" and message.content.strip():
                if _UNPARSED_CALL.search(message.content):
                    # A model leaked its raw tool-call syntax; never show it.
                    skipped_noise = True
                    continue
                text = clean_model_text(message.content)
                if text:
                    return text.removesuffix("TERMINATE").strip()
        if skipped_noise:
            return (
                "That answer did not come back cleanly. Please ask again - a different "
                "model should handle it."
            )
        return "No textual answer was produced."

    async def run(self, task: str, session_id: str = "default", user: str | None = None) -> str:
        """Run one task to completion and return the final user-facing answer.

        ``user`` selects whose Google token the tools may use. ``None`` means the
        owner's token (Slack, scripts, API-key clients); a browser session id
        means that visitor's own mailbox, and nothing else.
        """
        task = (task or "").strip()
        if not task:
            return "Please send a non-empty request."
        if len(task) > 8000:
            task = task[:8000]

        await self.start()
        assert self._team is not None

        async with self._lock:
            # Set inside the lock: the pointer is process-wide, so it must not be
            # swapped while another run is using it.
            google_auth.set_active_user(user)
            full_task = self._task_with_context(task, session_id)
            fast = self._use_fast_path(task)
            agent_logger.run_started(session_id, task)
            started = time.monotonic()
            try:
                if fast:
                    # A fresh single agent per request: no cross-request state.
                    agent = self.build_direct(_direct_profile(task))
                    result = await asyncio.wait_for(
                        agent.run(task=full_task),
                        timeout=settings.run_timeout_seconds,
                    )
                else:
                    await self._team.reset()
                    result = await asyncio.wait_for(
                        self._consume(full_task, session_id),
                        timeout=settings.run_timeout_seconds,
                    )
                answer = self._final_text(result)
                agent_logger.run_finished(session_id, answer, ok=True)
            except asyncio.TimeoutError:
                answer = (
                    f"The task took longer than {settings.run_timeout_seconds}s and was stopped. "
                    "Try a smaller, more specific request."
                )
                agent_logger.run_finished(session_id, answer, ok=False)
                logger.warning("Run timed out | session=%s", session_id)
            except Exception as exc:  # keeps the API/Slack alive on agent failure
                from app.services.llm import AllProvidersUnavailable

                if isinstance(exc, AllProvidersUnavailable):
                    # This message is written for users (no keys, ids or codes).
                    answer = str(exc)
                else:
                    logger.exception("Agent run failed | session=%s", session_id)
                    answer = (
                        "Something went wrong while working on that request, so it was stopped. "
                        "Please try again, or rephrase it more specifically. "
                        "(Details are in the server log.)"
                    )
                agent_logger.run_finished(session_id, answer, ok=False)
            finally:
                try:
                    if not fast:
                        await self._team.reset()
                except Exception:  # pragma: no cover
                    logger.exception("Agent reset failed")
                google_auth.clear_active_user()
                logger.info(
                    "run | session=%s | path=%s | %.1fs",
                    session_id,
                    "direct" if fast else "team",
                    time.monotonic() - started,
                )

        self._remember(session_id, task, answer)
        return answer

    # --------------------------------------------------------------- metadata
    def describe(self) -> dict:
        from app.services.llm import provider_summary

        agents = []
        if self._team is not None:
            agents = [
                {"name": a.name, "description": a.description}
                for a in self._team._participants  # type: ignore[attr-defined]
            ]
        provider = provider_summary()
        return {
            "orchestrator": "MagenticOneGroupChat",
            "provider": provider["provider"],
            "provider_label": provider["label"],
            "model": provider["model"],
            "free": provider["free"],
            "failover": provider["failover"],
            "candidates": provider["candidates"],
            "max_turns": settings.max_turns,
            "max_stalls": settings.max_stalls,
            "fast_path": settings.agent_fast_path,
            "agents": agents,
        }


orchestrator = PersonalAssistantOrchestrator()

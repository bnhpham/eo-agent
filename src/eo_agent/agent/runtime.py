"""
Long-lived agent runtime.

MCP stdio sessions are bound to the event loop that opened them, and Streamlit reruns the script in fresh threads.
So one asyncio loop runs in a background thread for the lifetime of the process. The MCP servers stay connected there
(the ML models stay loaded in the analysis server) and turns are submitted with run_coroutine_threadsafe.
"""

import asyncio
import logging
import sqlite3
import threading
from collections import defaultdict
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

from pydantic_ai import Agent, ModelMessage, ModelMessagesTypeAdapter, UsageLimits
from pydantic_ai.exceptions import ModelAPIError, ModelAuthenticationError, ModelConnectionError, ModelQuotaExceededError, ModelRateLimitError, UsageLimitExceeded
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider

from eo_agent.agent.artifacts import ToolRecord, TurnArtifacts, collect
from eo_agent.agent.guardrails import UNGROUNDED_WARNING, check_area_grounding, validate_user_input
from eo_agent.agent.instructions import build_instructions
from eo_agent.agent.postprocess import ShownPair, shown_from_pairs
from eo_agent.agent.servers import AnalysisServer, RecordingMCPServer, build_servers
from eo_agent.config import Settings
from eo_agent.schemas import utc_now

logger = logging.getLogger(__name__)

STARTUP_TIMEOUT_S = 120
MAX_AGENT_TURNS = 25


@dataclass
class TurnResult:
    answer: str
    artifacts: TurnArtifacts = field(default_factory=TurnArtifacts)
    notes: list[str] = field(default_factory=list)


class AgentRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_name = settings.anthropic_model
        self._model: AnthropicModel | None = None
        self._history_db = settings.data_dir / "sessions.db"
        self.server_status: dict[str, bool] = {}
        self.startup_error: str | None = None
        self.startup_warnings: list[str] = []
        self._recorder: list[ToolRecord] = [] # raw tool-call results for the current turn
        self._servers: list[RecordingMCPServer] = []
        self._session_area_values: dict[str, list[float]] = defaultdict(list)
        self._session_shown: dict[str, list[ShownPair]] = defaultdict(list)
        self._turn_lock = threading.Lock() #  let only one turn run at a time
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="agent-runtime", daemon=True) # prepare a thread whose job is to run the loop forever
        self._stack: AsyncExitStack | None = None # asynchronous context manager

    def start(self) -> None:
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        
        # The Claude model is created once and shared by every turn
        if self.settings.anthropic_api_key:
            provider = AnthropicProvider(api_key=self.settings.anthropic_api_key.get_secret_value())
            self._model = AnthropicModel(self.model_name, provider=provider)
        else:
            self.startup_error = "ANTHROPIC_API_KEY is not set. Add it to .env (see README)."
        
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._connect(), self._loop).result(timeout=STARTUP_TIMEOUT_S)

    # Start all MCP servers
    async def _connect(self) -> None:
        self._stack = AsyncExitStack()
        
        for server in build_servers(self.settings, self._recorder):
            try:
                await self._stack.enter_async_context(server) # start server and wait until it is ready
                self._servers.append(server)
                self.server_status[server.name] = True
            except Exception as exc:
                logger.exception("MCP server %s failed to start", server.name)
                self.server_status[server.name] = False
                self.startup_warnings.append(f"MCP server '{server.name}' failed to start: {exc}")

        # If all servers failed to start
        if not self._servers and not self.startup_error:
            self.startup_error = " ".join(self.startup_warnings) or "No MCP server could be started."

    # Create Agent
    def _agent(self) -> Agent:
        cdse_connected = self.server_status.get("cdse", False)

        # Settings left as None are not sent, so Claude uses its own defaults.
        # Thinking is not configured here. Current Claude models decide by themselves how much to think, guided by the effort.
        model_settings: AnthropicModelSettings = {}
        if self.settings.anthropic_effort:
            model_settings["anthropic_effort"] = self.settings.anthropic_effort
        if self.settings.anthropic_max_tokens:
            model_settings["max_tokens"] = self.settings.anthropic_max_tokens

        # Every MCP server is a toolset. The model sees the tools of all toolsets (filtered by their allow-lists).
        return Agent(self._model,
                     name="EO disaster monitor",
                     instructions=build_instructions(utc_now().date(), cdse_connected, self.settings.max_pairs_per_answer),
                     toolsets=[server.as_toolset() for server in self._servers],
                     model_settings=model_settings)

    # Run the agent loop: Claude answers, calls tools, reads the results and repeats until it has a final answer
    async def _run(self, session_id: str, text: str) -> str:
        history = self._load_history(session_id)

        # request_limit caps the number of model calls per turn, so a confused model cannot loop forever
        result = await self._agent().run(text, message_history=history, usage_limits=UsageLimits(request_limit=MAX_AGENT_TURNS))

        # all_messages() is the old history plus this turn, so the next turn continues the same conversation
        self._save_history(session_id, result.all_messages_json())
        return str(result.output or "")

    # Chat history lives in SQLite (data/sessions.db), one row per session with all messages as JSON.
    # So a conversation survives an app restart.
    def _load_history(self, session_id: str) -> list[ModelMessage]:
        with sqlite3.connect(self._history_db) as db:
            db.execute("CREATE TABLE IF NOT EXISTS chat_history (session_id TEXT PRIMARY KEY, messages TEXT NOT NULL)")
            row = db.execute("SELECT messages FROM chat_history WHERE session_id = ?", (session_id,)).fetchone()
        return ModelMessagesTypeAdapter.validate_json(row[0]) if row else []

    def _save_history(self, session_id: str, messages_json: bytes) -> None:
        with sqlite3.connect(self._history_db) as db:
            db.execute("INSERT OR REPLACE INTO chat_history (session_id, messages) VALUES (?, ?)", (session_id, messages_json.decode("utf-8")))

    # Let Agent answer user input
    def run_turn(self, session_id: str, text: str) -> TurnResult:

        # Input guardrail: Examine user input and immediately return a fallback response if input is unusable. Agent never receives such input 
        problem = validate_user_input(text)
        if problem:
            return TurnResult(answer=problem)
        
        if self.startup_error:
            return TurnResult(answer=f"The agent is not available: {self.startup_error}")
        
        with self._turn_lock:
            # Clear tool-call results from previous turn
            self._recorder.clear()

            # Every AnalysisServer is given a list of image pairs this session has already shown the user.
            # Each AnalysisServer's select tool uses these image pairs to skip those post dates when the user asks for another image of the same area.
            for server in self._servers:
                if isinstance(server, AnalysisServer):
                    server.set_shown(self._session_shown[session_id])

            try:
                answer = asyncio.run_coroutine_threadsafe(self._run(session_id, text), self._loop).result()
            # PydanticAI turns Anthropic API errors into its own error classes. Each one gets a readable answer.
            except UsageLimitExceeded:
                answer = "I stopped because the task needed too many tool calls. Please narrow the question (e.g. one event, a smaller area)."
            except ModelAuthenticationError:
                answer = "Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env."
            except (ModelRateLimitError, ModelQuotaExceededError) as exc:
                answer = f"Anthropic rate limit or quota exceeded: {exc}"
            except ModelConnectionError as exc:
                answer = f"Could not reach the Anthropic API: {exc}"
            except ModelAPIError as exc:
                answer = f"The Anthropic API returned an error: {exc}"
            except Exception as exc:
                logger.exception("agent turn failed")
                answer = f"The agent failed with an unexpected error: {type(exc).__name__}: {exc}"
            artifacts = collect(list(self._recorder))

        # Add new retrieved images to the list of already shown images
        self._session_shown[session_id].extend(shown_from_pairs(artifacts.pairs))

        # Output guardrail: Flag fabricated numbers
        area_values = self._session_area_values[session_id]
        area_values.extend(artifacts.area_values)
        report = check_area_grounding(answer, area_values)

        notes: list[str] = []
        if not report.ok:
            notes.append(UNGROUNDED_WARNING.format(values=", ".join(f"{value:g}" for value in report.ungrounded_values)))
        notes.extend(f"Tool problem: {error}" for error in artifacts.tool_errors)
        
        return TurnResult(answer=answer, artifacts=artifacts, notes=notes)

    def close(self) -> None:
        # Shut all MCP servers down
        if self._stack is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._stack.aclose(), self._loop).result(timeout=30)
            except Exception:
                logger.exception("error while closing MCP servers")
        
        self._loop.call_soon_threadsafe(self._loop.stop)

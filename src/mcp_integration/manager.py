"""
MCPManager — owns live client sessions for configured MCP servers.

One session per server. Each session holds a long-running asyncio task that
keeps the transport + ClientSession open; the manager hands out tool calls
to that task via direct method invocation on the live session object.

Lifecycle task ownership matters: the mcp SDK's transports (stdio in
particular) use anyio task groups that must be entered and exited from the
same task. We run the session's entire lifetime inside a dedicated task
and tear it down by setting an asyncio.Event it's awaiting.
"""

import asyncio
import re
from contextlib import asynccontextmanager
import json
import logging
import os
import time
from typing import Any, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

try:
    from mcp.client.sse import sse_client
except ImportError:  # older SDKs
    sse_client = None  # type: ignore

try:  # mcp 2.x renamed it and moved headers onto the http client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
except ImportError:
    streamable_http_client = None  # type: ignore

try:
    from mcp.shared.exceptions import ConnectionClosedError, SessionNotFoundError
    _LOST_ERRORS: tuple = (ConnectionClosedError, SessionNotFoundError)
except ImportError:  # older SDKs raise a plain McpError
    _LOST_ERRORS = ()

from .models import MCPServerConfig, MCPTool
from .registry import MCPRegistry

logger = logging.getLogger(__name__)


def _field(obj, *names, default=None):
    """Read the first attribute that exists, by any of its historical names.

    The MCP Python SDK renamed its pydantic model fields from the wire's
    camelCase to snake_case in 2.0 (`Tool.inputSchema` → `Tool.input_schema`,
    `CallToolResult.isError` → `is_error`). Both spellings are accepted here
    so the client works against either SDK major version — the servers we
    launch are third-party and pin their own `mcp`, so a single hard-coded
    spelling would break on whichever side moved first.

    This mattered silently: the old `getattr(result, "isError", False)` kept
    returning False against a 2.x SDK, so every failed tool call was reported
    to the model as a successful one.
    """
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


TOOL_CALL_TIMEOUT = 30.0
# 60s allows a first-run `npx -y @some/package` to download its deps.
STARTUP_TIMEOUT = 60.0
# How often enabled servers with no live session are started again.
RETRY_INTERVAL = 300.0


class MCPSessionError(Exception):
    """Something went wrong with an MCP session."""


def _connection_lost(e: Exception) -> bool:
    """The server died, or (HTTP) came back without our session.

    Older SDKs are matched on their wording, not on the error code: servers
    use the same codes for errors of their own.
    """
    message = str(getattr(getattr(e, "error", None), "message", "")).lower()
    return isinstance(e, _LOST_ERRORS) or message in (
        "connection closed", "session terminated",
    )


class _MCPSession:
    """Holds one running client session for one MCP server."""

    def __init__(self, config: MCPServerConfig):
        self.config = config
        self.tools: list[MCPTool] = []
        self.instructions: str = ""  # server's self-description from initialize
        self.started_at: Optional[float] = None
        self.last_error: Optional[str] = None

        self._session: Optional[ClientSession] = None
        self._task: Optional[asyncio.Task] = None
        self._ready: Optional[asyncio.Event] = None
        self._stop: Optional[asyncio.Event] = None

    @property
    def running(self) -> bool:
        return self._session is not None and self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.running:
            return

        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        startup_error: list[BaseException] = []
        self._task = asyncio.create_task(
            self._run(self._ready, self._stop, startup_error),
            name=f"mcp-session-{self.config.name}",
        )

        # Wait for the task to either become ready or die during startup.
        ready_task = asyncio.create_task(self._ready.wait())
        try:
            done, _ = await asyncio.wait(
                {ready_task, self._task},
                timeout=STARTUP_TIMEOUT,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not ready_task.done():
                ready_task.cancel()

        if self._task.done():
            # Startup failed — surface the error
            try:
                self._task.result()
            except BaseException as e:
                self.last_error = str(e)
                raise MCPSessionError(f"{self.config.name}: startup failed: {e}") from e
            raise MCPSessionError(f"{self.config.name}: session exited before ready")

        if not self._ready.is_set():
            # Timed out — kill the task and bail. It's stuck in the handshake,
            # so it would never see the stop event, and its process would
            # outlive every retry.
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=10.0)
            raise MCPSessionError(f"{self.config.name}: startup timed out")

    async def stop(self) -> None:
        if self._stop:
            self._stop.set()
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=10.0)
            except asyncio.TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except (asyncio.CancelledError, Exception):
                    pass
            except Exception:
                pass  # it had already died; _run logged why
        self._task = None
        self._session = None
        self._ready = None
        self._stop = None

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        if not self._session:
            raise MCPSessionError(f"{self.config.name}: not running")
        try:
            result = await asyncio.wait_for(
                self._session.call_tool(tool_name, arguments),
                timeout=TOOL_CALL_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise MCPSessionError(f"Tool {tool_name} timed out after {TOOL_CALL_TIMEOUT}s")
        return _flatten_result(result)

    async def _open_transport(self):
        """Return the async context manager for this server's transport."""
        cfg = self.config
        if cfg.transport == "stdio":
            if not cfg.command:
                raise MCPSessionError("stdio server is missing command")
            # Only the server's own configured env, layered by the SDK over
            # its safe allowlist (PATH, HOME, ...). Deliberately NOT merged
            # over os.environ: that handed every third-party server process
            # the bot's full environment — LLM keys, Signal credentials, the
            # admin password hash — and nothing needs it, since every server
            # that requires a credential already declares it explicitly.
            merged_env = dict(cfg.env) if cfg.env else None
            params = StdioServerParameters(
                command=cfg.command,
                args=list(cfg.args or []),
                env=merged_env,
            )
            return stdio_client(params)
        if cfg.transport == "sse":
            if sse_client is None:
                raise MCPSessionError("sse_client unavailable in installed mcp SDK")
            if not cfg.url:
                raise MCPSessionError("sse server is missing url")
            return sse_client(cfg.url, headers=cfg.headers or None)
        if cfg.transport == "http":
            if streamable_http_client is None:
                raise MCPSessionError("streamable_http_client unavailable in installed mcp SDK")
            if not cfg.url:
                raise MCPSessionError("http server is missing url")
            if not cfg.headers:
                return streamable_http_client(cfg.url)
            return _http_with_headers(cfg.url, cfg.headers)
        raise MCPSessionError(f"Unknown transport: {cfg.transport}")

    async def _run(
        self,
        ready: asyncio.Event,
        stop: asyncio.Event,
        startup_error: list[BaseException],
    ) -> None:
        """Long-running task that holds the session open until stopped."""
        try:
            transport_cm = await self._open_transport()
            async with transport_cm as transport:
                # Every transport yields (read, write) first.
                read, write = transport[0], transport[1]
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.instructions = (getattr(init, "instructions", None) or "").strip()
                    listing = await session.list_tools()
                    self.tools = [
                        MCPTool(
                            server_name=self.config.name,
                            name=t.name,
                            description=(t.description or ""),
                            input_schema=(
                                _field(t, "input_schema", "inputSchema")
                                or {"type": "object", "properties": {}}
                            ),
                        )
                        for t in listing.tools
                    ]
                    self._session = session
                    self.started_at = time.time()
                    self.last_error = None
                    ready.set()
                    await stop.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as e:
            self.last_error = str(e)
            startup_error.append(e)
            logger.error(f"MCP session {self.config.name} exited: {e}")
            raise


@asynccontextmanager
async def _http_with_headers(url: str, headers: dict):
    """streamable_http_client never closes a client it's handed, so own it."""
    async with create_mcp_http_client(headers=headers) as client:
        async with streamable_http_client(url, http_client=client) as transport:
            yield transport


def _flatten_result(result) -> str:
    """Collapse an mcp CallToolResult into a plain-text string."""
    # `result.content` is a list of content parts. For phase 3 we flatten
    # text parts and stringify the rest.
    out_parts: list[str] = []
    content = getattr(result, "content", None) or []
    for part in content:
        text = getattr(part, "text", None)
        if text:
            out_parts.append(text)
            continue
        data = getattr(part, "data", None)
        if data:
            out_parts.append(f"<binary: {len(data)} bytes>")
            continue
        out_parts.append(json.dumps(_coerce(part)))
    if _field(result, "is_error", "isError", default=False):
        return "ERROR: " + "\n".join(out_parts) if out_parts else "ERROR (no detail)"
    return "\n".join(out_parts) if out_parts else "(no result)"


def _coerce(obj) -> Any:
    try:
        return obj.model_dump() if hasattr(obj, "model_dump") else str(obj)
    except Exception:
        return str(obj)


class MCPManager:
    """Coordinates multiple MCP sessions. All async ops run on the same loop."""

    def __init__(self, registry: MCPRegistry):
        self.registry = registry
        self.jev = None
        self._sessions: dict[int, _MCPSession] = {}
        self._lock = asyncio.Lock()
        # Stopped on purpose, so not to be started again automatically.
        self._stopped: set[int] = set()
        self._restarts: set[asyncio.Task] = set()

    async def start_server(self, server_id: int) -> _MCPSession:
        self._stopped.discard(server_id)
        return await self._start(server_id)

    async def _start(self, server_id: int) -> _MCPSession:
        async with self._lock:
            if server_id in self._stopped:
                raise MCPSessionError(f"Server {server_id} was stopped")
            existing = self._sessions.get(server_id)
            if existing and existing.running:
                return existing

            cfg = await self.registry.get(server_id)
            if not cfg or cfg.id is None:
                raise MCPSessionError(f"Server {server_id} not found")
            session = _MCPSession(cfg)
            try:
                await session.start()
            except Exception:
                self._sessions.pop(server_id, None)
                raise
            self._sessions[server_id] = session
            logger.info(f"MCP {cfg.name} started with {len(session.tools)} tool(s)")
            return session

    async def stop_server(self, server_id: int) -> None:
        self._stopped.add(server_id)
        async with self._lock:
            session = self._sessions.pop(server_id, None)
        if session:
            await session.stop()
            logger.info(f"MCP {session.config.name} stopped")

    async def restart_server(self, server_id: int) -> _MCPSession:
        await self.stop_server(server_id)
        return await self.start_server(server_id)

    async def start_all_enabled(self) -> None:
        configs = await self.registry.list()
        for cfg in configs:
            if cfg.enabled and cfg.id is not None and cfg.id not in self._stopped:
                try:
                    await self._start(cfg.id)
                except Exception as e:
                    logger.error(f"MCP {cfg.name} failed to start: {e}")

    async def keep_enabled_running(self) -> None:
        """Bring back enabled servers that died or never came up."""
        while True:
            await asyncio.sleep(RETRY_INTERVAL)
            try:
                await self.start_all_enabled()
            except Exception as e:
                logger.error(f"MCP retry sweep failed: {e}")

    async def _replace(self, server_id: int, dead: _MCPSession) -> None:
        async with self._lock:
            if self._sessions.get(server_id) is not dead:
                return  # stopped, or another failed call got here first
            del self._sessions[server_id]
        await dead.stop()
        try:
            await self._start(server_id)
        except Exception as e:
            logger.error(f"MCP {dead.config.name} failed to restart: {e}")

    async def stop_all(self) -> None:
        for sid in list(self._sessions.keys()):
            try:
                await self.stop_server(sid)
            except Exception as e:
                logger.error(f"MCP stop error for {sid}: {e}")

    def get_session(self, server_id: int) -> Optional[_MCPSession]:
        return self._sessions.get(server_id)

    def all_tools(self) -> list[MCPTool]:
        tools: list[MCPTool] = []
        for s in self._sessions.values():
            if s.running:
                tools.extend(s.tools)
        return tools

    def server_summaries(self) -> dict[str, str]:
        """Server name -> first sentence of its own description
        (capped), so models can tell which server covers which topics."""
        # Last-known text even while a server restarts: these feed the cached
        # system prompt, which must not change with session health.
        out = {}
        for s in self._sessions.values():
            if s.instructions:
                first = re.split(r"(?<=[.!?])\s", s.instructions, maxsplit=1)[0]
                out[s.config.name] = first[:300]
        return out

    def status(self) -> dict[int, dict]:
        """Snapshot of per-server state."""
        out = {}
        for sid, s in self._sessions.items():
            out[sid] = {
                "running": s.running,
                "tool_count": len(s.tools),
                "started_at": s.started_at,
                "last_error": s.last_error,
            }
        return out

    async def call_tool(self, qualified_name: str, arguments: dict) -> str:
        server_name, _, tool_name = qualified_name.partition("__")
        if not tool_name:
            raise MCPSessionError(f"Invalid qualified tool name: {qualified_name!r}")
        for sid, s in self._sessions.items():
            if s.config.name == server_name and s.running:
                try:
                    return await s.call_tool(tool_name, arguments)
                except Exception as e:
                    if _connection_lost(e):
                        # In the background: a start can take a minute. The
                        # call isn't retried, since it may have gone through.
                        logger.warning(f"MCP {server_name} died; restarting it")
                        task = asyncio.create_task(self._replace(sid, s))
                        self._restarts.add(task)
                        task.add_done_callback(self._restarts.discard)
                    raise
        raise MCPSessionError(f"MCP server '{server_name}' is not running")

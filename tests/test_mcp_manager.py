"""An MCP server that dies comes back by itself; one the admin stopped doesn't.

Runs real servers, so the death is the one the SDK actually reports.
"""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys

import pytest

from src.mcp_integration import manager as manager_mod
from src.mcp_integration.manager import MCPManager
from src.mcp_integration.models import MCPServerConfig

SERVER = """
import os
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer
server = MCPServer("fragile")

@server.tool()
def ping() -> str:
    return str(os.getpid())

@server.tool()
def die() -> str:
    os._exit(1)

server.run()
"""

HTTP_SERVER = """
import sys, uvicorn
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer
server = MCPServer("web")

@server.tool()
def ping() -> str:
    return "pong"

uvicorn.run(server.streamable_http_app(), port=int(sys.argv[1]), log_level="error")
"""


class _Registry:
    def __init__(self, *configs):
        self.configs = configs

    async def list(self):
        return list(self.configs)

    async def get(self, server_id):
        return next((c for c in self.configs if c.id == server_id), None)


def _config(server_id, name, *args):
    return MCPServerConfig(
        id=server_id, name=name, transport="stdio", enabled=True,
        command=sys.executable, args=list(args),
    )


@pytest.fixture
async def manager(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    m = MCPManager(_Registry(_config(1, "fragile", str(script))))
    yield m
    await m.stop_all()


@pytest.mark.asyncio
async def test_dead_server_is_restarted_once(manager):
    await manager.start_all_enabled()
    first = manager.get_session(1)
    results = await asyncio.gather(
        manager.call_tool("fragile__die", {}),
        manager.call_tool("fragile__die", {}),
        return_exceptions=True,
    )
    assert all(isinstance(r, Exception) for r in results)
    await asyncio.gather(*manager._restarts)
    second = manager.get_session(1)
    assert second is not first
    assert (await manager.call_tool("fragile__ping", {})).isdigit()
    # A late failure from the old session leaves the new one alone.
    await manager._replace(1, first)
    assert manager.get_session(1) is second


@pytest.mark.asyncio
async def test_http_server_that_restarted_is_reconnected(tmp_path, monkeypatch):
    """The new process answers, but no longer knows the old session."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    script = tmp_path / "http_server.py"
    script.write_text(HTTP_SERVER)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    async def launch():
        proc = subprocess.Popen([sys.executable, str(script), str(port)])
        for _ in range(200):
            await asyncio.sleep(0.05)
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
        return proc

    manager = MCPManager(_Registry(MCPServerConfig(
        id=1, name="web", transport="http", enabled=True,
        url=f"http://127.0.0.1:{port}/mcp",
    )))
    proc = await launch()
    try:
        await manager.start_server(1)
        proc.kill()
        proc.wait()
        proc = await launch()
        with pytest.raises(Exception):
            await manager.call_tool("web__ping", {})
        await asyncio.gather(*manager._restarts)
        assert await manager.call_tool("web__ping", {}) == "pong"
        await manager.stop_all()
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.asyncio
async def test_session_that_crashed_can_be_restarted(manager):
    await manager.start_all_enabled()
    session = manager.get_session(1)

    async def crashed():
        raise RuntimeError("transport died")

    real, session._task = session._task, asyncio.create_task(crashed())
    await asyncio.wait({session._task})
    try:
        assert (await manager.restart_server(1)).running
    finally:
        real.cancel()
        await asyncio.wait({real})


@pytest.mark.asyncio
async def test_sweep_starts_failed_servers_but_not_stopped_ones(manager, monkeypatch):
    monkeypatch.setattr(manager_mod, "RETRY_INTERVAL", 0.01)
    good_args = manager.registry.configs[0].args
    manager.registry.configs[0].args = ["-c", "raise SystemExit(1)"]
    await manager.start_all_enabled()
    assert manager.get_session(1) is None

    manager.registry.configs[0].args = good_args
    sweep = asyncio.create_task(manager.keep_enabled_running())
    try:
        for _ in range(500):
            if manager.get_session(1):
                break
            await asyncio.sleep(0.02)
        assert manager.get_session(1).running
        await manager.stop_server(1)
        await asyncio.sleep(0.1)
        assert manager.get_session(1) is None
        assert (await manager.start_server(1)).running
    finally:
        sweep.cancel()


@pytest.mark.asyncio
async def test_startup_timeout_kills_the_server_process(monkeypatch):
    """Otherwise each retry of a hung server leaves another one behind."""
    monkeypatch.setattr(manager_mod, "STARTUP_TIMEOUT", 0.2)
    session = manager_mod._MCPSession(
        _config(2, "hung", "-c", "import sys; sys.stdin.read()"),
    )
    with pytest.raises(manager_mod.MCPSessionError, match="timed out"):
        await session.start()
    assert session._task.done()

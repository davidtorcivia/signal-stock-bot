"""A model with no tools on this turn isn't told to call any."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.bots import Bot

from .ask_harness import Room, ready_client

DAVE = "+15550000001"
TOOL_TAGS = (
    "tarot_tool", "iching_tool", "portfolio_journal", "deep_think_tool",
    "mcp_broker", "memory_tools", "python_tool",
)


@pytest.fixture
def room(tmp_path):
    def build(mode="replace", deep_think_enabled=True, **bot):
        helper = ready_client(think=AsyncMock(return_value="notes: AAPL 200"))
        room = Room(
            tmp_path, ["fine"], deep_think=helper,
            portfolio_journal=SimpleNamespace(),
            mcp_manager=SimpleNamespace(
                all_tools=lambda: [], server_names=lambda: ["pyodide"],
                server_summaries=lambda: {"pyodide": "python"},
            ),
            bot=Bot(
                id=1, slug="b", display_name="Artaud", deep_think_mode=mode,
                deep_think_enabled=deep_think_enabled, **bot,
            ),
        )
        room.policy.mcp_servers = ["pyodide"]
        room.policy.command_mode = "allow_all"
        room.helper = helper
        room.ask._tool_bot_for = lambda ctx: helper
        return room
    return build


@pytest.mark.parametrize("mode", ["research", "tool_bot"])
async def test_a_writer_without_tools_gets_no_tool_instructions(room, mode):
    r = room(mode)
    await r.asks(DAVE, "think hard about AAPL")
    assert not r.llm.tool_names()
    system = r.llm.system()
    assert not [tag for tag in TOOL_TAGS if f"<{tag}>" in system]
    assert "You have no tools on this turn" in system
    assert "Call deep_think" not in r.llm.prompt()
    assert "Call deep_think" not in r.helper.think.call_args.kwargs["context"]


async def test_a_writer_with_tools_keeps_its_instructions(room):
    r = room()
    await r.asks(DAVE, "think hard about AAPL")
    assert "deep_think" in r.llm.tool_names()
    system = r.llm.system()
    assert "<tarot_tool>" in system and "<deep_think_tool>" in system
    assert "You have no tools" not in system
    assert "Call deep_think now" in r.llm.prompt()


async def test_a_photo_gives_the_writer_its_tools_back(room):
    r = room("research", vision_enabled=True)
    photo = {"mime": "image/png", "data_b64": "aGk=", "filename": "a.png"}
    await r.asks(DAVE, "what is this?", inbound_images=[photo])
    r.helper.think.assert_not_called()
    assert r.llm.tool_names()
    assert "<tarot_tool>" in r.llm.system()
    assert "You have no tools" not in r.llm.system()


async def test_the_kill_switch_hides_deep_think_from_the_prompt_too(room):
    r = room(deep_think_enabled=False)
    await r.asks(DAVE, "think hard about AAPL")
    assert "deep_think" not in r.llm.tool_names()
    assert "deep_think" not in r.llm.system()
    assert "deep_think" not in r.llm.prompt()

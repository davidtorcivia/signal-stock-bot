"""Telling a bot to shut up: one response, then an escalating timeout on
its unprompted reactions and replies in that group."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bots.models import Bot
from src.llm import reactor as reactor_mod
from src.llm.reactor import EmojiReactor, is_hush
from src.settings_store import SettingsStore


def _reactor(tmp_path):
    store = SettingsStore(str(tmp_path / "settings.db"))
    store.set("reactor_enabled", "true")
    signal = MagicMock()
    signal.send_reaction = AsyncMock(return_value=True)
    llm = MagicMock()
    llm.chat_with_tools = AsyncMock()
    return EmojiReactor(store, llm, signal), signal, llm


def test_is_hush():
    for t in ["shut up sigil", "Sigil, stop talking", "stfu", "pause",
              "artaud time out", "ok enough", "go away bot", "sigil, pause",
              "stop sigil", "@Sigil quiet please!", "that\u2019s enough bot",
              "hey sigil, stop", "sigil stop reacting", "sigil and artaud stop",
              "ok sigil thats enough", "sigil go to sleep", "sigil quiet down"]:
        assert is_hush(t, ["sigil", "artaud"]), t
    for t in ["what happens when trading is paused for the day",
              "why did the stock stop going up", "can you be quiet?",
              "TSLA looks quiet today, nothing moving at all",
              "my stop got hit", "stop loss hit", "@Sigil trading halt pause",
              "quiet day", "$TSLA stop hit", "time to sleep",
              "sigil set stop", "stop posting losses sigil"]:
        assert not is_hush(t, ["sigil", "artaud"]), t


def test_command_is_a_hush_only_when_unmistakable():
    assert is_hush("!sigil shut up", ["sigil"], is_command=True)
    for t in ["!alert AAPL stop 180", "!ask stop loss basics", "!stop"]:
        assert not is_hush(t, ["sigil"], is_command=True), t


def test_hush_escalates_and_resets(tmp_path, monkeypatch):
    r, _, _ = _reactor(tmp_path)
    base = reactor_mod.HUSH_BASE_SECONDS
    assert [r.hush("g", 1) for _ in range(3)] == [base, base * 2, base * 4]
    assert r.is_hushed("g", 1)
    assert not r.is_hushed("g", 2)
    later = time.time() + reactor_mod.HUSH_RESET_SECONDS + 10
    monkeypatch.setattr(reactor_mod.time, "time", lambda: later)
    assert r.hush("g", 1) == base


@pytest.mark.asyncio
async def test_addressed_hush_mutes_without_reacting(tmp_path):
    r, signal, llm = _reactor(tmp_path)
    bot = Bot(id=1, slug="sigil", display_name="Sigil", aliases=["sigil"])
    await r.maybe_react(sender="+1", message="sigil shut up", group_id="g",
                        target_timestamp=1, bot_will_reply=True, bot=bot)
    assert r.is_hushed("g", 1)
    signal.send_reaction.assert_not_called()
    # While muted, nothing reaches the model.
    await r.maybe_react(sender="+1", message="a long enough message to react to",
                        group_id="g", target_timestamp=2, bot=bot)
    llm.chat_with_tools.assert_not_called()


@pytest.mark.asyncio
async def test_unaddressed_hush_only_hits_bot_that_just_chimed_in(tmp_path):
    r, signal, _ = _reactor(tmp_path)
    sigil = Bot(id=1, slug="sigil", display_name="Sigil", aliases=["sigil"])
    artaud = Bot(id=2, slug="artaud", display_name="Artaud", aliases=["artaud"])
    await r.maybe_react(sender="+1", message="shut up", group_id="g",
                        target_timestamp=1, bot=sigil, candidate_bots=[sigil, artaud])
    assert not r.is_hushed("g", 1)  # nobody chimed in; aimed at a human
    r.mark_implicit_response("g", bot_id=2)
    await r.maybe_react(sender="+1", message="shut up", group_id="g",
                        target_timestamp=2, bot=sigil, candidate_bots=[sigil, artaud])
    assert r.is_hushed("g", 2) and not r.is_hushed("g", 1)
    assert signal.send_reaction.await_args.kwargs["emoji"] == "🤐"


@pytest.mark.asyncio
async def test_trading_talk_does_not_mute(tmp_path):
    r, _, _ = _reactor(tmp_path)
    bot = Bot(id=1, slug="sigil", display_name="Sigil", aliases=["sigil"])
    for i, (text, is_command) in enumerate([
        ("!alert AAPL stop 180", True), ("@Sigil trading halt pause", False),
    ]):
        await r.maybe_react(sender="+1", message=text, group_id="g",
                            target_timestamp=i + 1, bot_will_reply=True,
                            is_command=is_command, bot=bot)
    assert not r.is_hushed("g", 1)
    # A tapped mention carries the account's profile name, not the bot's.
    await r.maybe_react(sender="+1", message="[@mention: ...4810] pause",
                        group_id="g", target_timestamp=9, bot_will_reply=True,
                        bot=bot)
    assert r.is_hushed("g", 1)


@pytest.mark.asyncio
async def test_dispatcher_flags_prefixed_commands():
    import asyncio

    from src.commands.dispatcher import CommandDispatcher

    reactor = MagicMock()
    reactor.maybe_react = AsyncMock(return_value=None)
    d = CommandDispatcher(prefix="/", enable_inline_symbols=False, reactor=reactor)
    for text, expected in [("/nosuchcommand stop", True), ("stop", False)]:
        await d.dispatch(sender="+15551112222", message=text, group_id="g",
                         target_timestamp=1)
        await asyncio.sleep(0)
        assert reactor.maybe_react.call_args.kwargs["is_command"] is expected

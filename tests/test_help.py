"""!help against the commands the real bot registers."""

from types import SimpleNamespace

import pytest

from src.commands.base import CommandContext
from src.config import Config
from src.contexts.policy import ContextPolicy, MODE_ALLOW_ALL, MODE_ALLOW_LIST, MODE_DENY_LIST
from src.main import create_dispatcher
from src.users import NameRegistry


@pytest.fixture
def help_cmd(tmp_path, monkeypatch):
    monkeypatch.setattr(  # would download the deck into data/
        "src.commands.tarot_command.ensure_deck_ready_async", lambda: None)
    db = str(tmp_path / "w.db")
    dispatcher = create_dispatcher(
        SimpleNamespace(providers=[]),
        Config(signal_phone_number="+15550000000", watchlist_db_path=db, bot_name="Sigil"),
        name_registry=NameRegistry(db),
    )
    return dispatcher.commands["help"]


def _policy(mode=MODE_ALLOW_ALL, commands=(), llm_intent=False):
    return ContextPolicy(
        id=1, kind="group", key="g1", command_mode=mode,
        commands=list(commands), llm_intent=llm_intent,
    )


async def _help(cmd, text="", *, policy=None, group_id="g1", bot=None):
    return await cmd.execute(CommandContext(
        sender="u", group_id=group_id, raw_message="", command="help",
        args=text.split(), policy=policy, bot=bot,
    ))


async def test_help_fits_on_a_phone_screen(help_cmd):
    text = (await _help(help_cmd, policy=_policy(llm_intent=True))).text
    assert len(text.splitlines()) <= 15
    assert "!predict AAPL" in text
    assert "!help markets, research, charts, options, macro, games, woo, personal, or all" in text


async def test_every_command_is_under_a_topic_and_every_topic_has_its_commands(help_cmd):
    listed = [n for _, _, names in help_cmd.CATEGORIES for n in names]
    # These need a database, a model or a data plan this bot wasn't given
    assert set(listed) - set(help_cmd._commands) == {
        "watch", "alert", "ask", "option", "chain"}
    assert set(help_cmd._commands) <= set(listed)
    assert len(listed) == len(set(listed))
    # A topic named like a command would hide behind it
    assert not {word for word, _, _ in help_cmd.CATEGORIES} & set(help_cmd._commands)


async def test_help_topic_lists_its_commands_one_line_each(help_cmd):
    text = (await _help(help_cmd, "games")).text
    assert "!predictions — " in text and "!tip — " in text and "!price" not in text
    # "macro" is also an alias of !economy
    assert "!credit — Live credit spreads\n" in (await _help(help_cmd, "Macro")).text

    everything = (await _help(help_cmd, "all")).text
    for name in help_cmd._commands:
        assert f"  !{name} — " in everything
    assert max(map(len, everything.splitlines())) <= 80


async def test_help_for_a_command_or_alias_still_explains_it(help_cmd):
    for typed in ("economy", "!economy", "eco"):
        assert "⌘ !economy" in (await _help(help_cmd, typed)).text


async def test_help_with_the_commands_bang_explains_it_too(dispatcher):
    """"!help !market" used to print the overview, then run !market"""
    result = await dispatcher.dispatch(sender="u", message="!help !market")
    assert result.text.startswith("⌘ !market") and "Usage:" in result.text


async def test_no_command_takes_anothers_alias(help_cmd):
    """!tip took !fund from !info"""
    owners = {}
    for cmd in help_cmd._commands.values():
        for word in (cmd.name, *cmd.aliases):
            assert owners.setdefault(word.lower(), cmd.name) == cmd.name


async def test_help_only_offers_what_the_chat_allows(help_cmd):
    no_games = _policy(MODE_DENY_LIST, ["predict", "predictions", "resolve", "leaderboard",
                                        "portfolio", "pnl", "trades", "tip", "tarot"])
    text = (await _help(help_cmd, policy=no_games)).text
    assert "games" not in text and "!predict" not in text and "!tarot" not in text
    assert not (await _help(help_cmd, "games", policy=no_games)).success
    assert "!tip" not in (await _help(help_cmd, "all", policy=no_games)).text

    # With only a few commands, a menu of topics would be longer than the list
    few = _policy(MODE_ALLOW_LIST, ["price", "tarot"])
    text = (await _help(help_cmd, policy=few)).text
    assert "!price — " in text and "!tarot — " in text and "More:" not in text


async def test_help_says_just_talk_to_me_only_where_that_works(help_cmd):
    chatty = _policy(llm_intent=True)
    assert "talk to me" not in (await _help(help_cmd, policy=_policy())).text
    artaud = SimpleNamespace(id=2, display_name="Artaud")
    text = (await _help(help_cmd, policy=chatty, bot=artaud)).text
    assert text.startswith("⌘ Artaud") and '"Artaud, how' in text
    dm = (await _help(help_cmd, policy=chatty, group_id=None)).text
    assert "Just talk to me, no commands needed" in dm and "reply to" not in dm

"""!name: people choose what the bot calls them."""

import time
from types import SimpleNamespace

import pytest

from src.commands.base import CommandContext
from src.commands.dispatcher import CommandDispatcher
from src.commands.name_command import NameCommand
from src.commands.portfolio_command import TipCommand
from src.commands.predict_command import PredictCommand, ResolveCommand
from src.commands.tools import BotCommandTools
from src.contexts.policy import ContextPolicy, MODE_DENY_LIST
from src.database import hash_phone
from src.paper_portfolio import PortfolioStore
from src.predictions import PredictionStore
from src.predictions_resolver import PredictionResolver
from src.users import NameRegistry

DAVE, TAY = "0b6cf2f2-1111-4111-8111-00000000a3f9", "0b6cf2f2-2222-4222-8222-00000000b7c1"


def _ctx(sender, text="", command="name", policy=None):
    return CommandContext(
        sender=sender, group_id="g1", raw_message=f"!{command} {text}",
        command=command, args=text.split(), policy=policy,
    )


@pytest.fixture
def names(tmp_path):
    return NameRegistry(str(tmp_path / "names.db"), bot_name="Sigil")


@pytest.fixture
def cmd(names):
    artaud = SimpleNamespace(slug="artaud", alias_set=lambda: {"artaud", "the poet"})
    return NameCommand(names, SimpleNamespace(list_sync=lambda: [artaud]))


async def test_setting_showing_and_changing_a_name(cmd, names, tmp_path):
    assert "don't have a name" in (await cmd.execute(_ctx(DAVE))).text
    assert "you're Dave" in (await cmd.execute(_ctx(DAVE, "Dave"))).text
    assert "You're Dave" in (await cmd.execute(_ctx(DAVE))).text
    assert names.label_for(DAVE) == "Dave"

    # Your own name again, in other capitals, isn't "taken"
    assert (await cmd.execute(_ctx(DAVE, "DAVE"))).success
    assert (await cmd.execute(_ctx(DAVE, "“Big Dave”"))).success
    assert NameRegistry(str(tmp_path / "names.db")).label_for(DAVE) == "Big Dave"
    # ...which leaves the old one free
    assert (await cmd.execute(_ctx(TAY, "Dave"))).success


@pytest.mark.parametrize("taken", [
    "dave", "DAVE", "Ｄａｖｅ", "Sigil", "artaud", "The Poet", "you", "me", "this chat",
])
async def test_a_name_that_already_means_someone_is_refused(cmd, names, taken):
    """Two people sharing a name would share memories."""
    await names.set_name("Dave", phone=DAVE)
    result = await cmd.execute(_ctx(TAY, taken))
    assert not result.success and "taken" in result.text
    assert names.label_for(TAY) == "...b7c1"


@pytest.mark.parametrize("bad", [
    "x" * 25, "[Dave", "[@mention: Dave]", "...a3f9", "4137", "Da\u200bve",
    "Da\u202eve", "*Dave*", "@", "Bot: Artaud", "Bot： Artaud",
])
async def test_names_that_would_confuse_a_list_or_a_prompt_are_refused(cmd, names, bad):
    result = await cmd.execute(_ctx(TAY, bad))
    assert not result.success and "won't work" in result.text
    assert names.label_for(TAY) == "...b7c1"


@pytest.mark.parametrize("good", ["Zoë", "大卫", "🦊", "O'Neil", "Dave S.", "J"])
async def test_ordinary_names_are_accepted(cmd, names, good):
    assert (await cmd.execute(_ctx(TAY, good))).success
    assert names.label_for(TAY) == good


async def test_renaming_covers_both_of_someones_accounts(cmd, names, tmp_path):
    """Their memories stay with their oldest account, before and after a restart"""
    phone = "+15550001111"
    await names.set_name("Dave", phone=phone)
    await names.set_name("Dave", phone=DAVE)
    await cmd.execute(_ctx(DAVE, "David"))
    for registry in (names, NameRegistry(str(tmp_path / "names.db"))):
        assert registry.label_for(phone) == registry.label_for(DAVE) == "David"
        assert registry.canonical_hash(hash_phone(DAVE)) == hash_phone(phone)


async def test_call_me_dave_reaches_the_command_as_a_tool(cmd, names):
    dispatcher = CommandDispatcher()
    dispatcher.register(cmd)
    tools = BotCommandTools(dispatcher)
    [schema] = tools.list_tools()
    assert "call me X" in schema["function"]["description"]
    assert "call me X" not in cmd.description
    await tools.call("bot__name", {"args": ["Dave"]}, _ctx(DAVE, "call me Dave", "ask"))
    assert names.label_for(DAVE) == "Dave"


async def test_names_and_tickers_stay_apart(cmd, names):
    """"!name Dave" then "!price it" looked up the ticker DAVE, and "!name That
    Guy" after "!price AAPL" saved AAPL Guy"""
    seen = []

    class Remembered:
        async def get_context(self, user_hash):
            return SimpleNamespace(last_symbol="AAPL")

        async def update_context(self, user_hash, symbol=None, intent=None):
            seen.append(symbol)

    dispatcher = CommandDispatcher(context_manager=Remembered())
    dispatcher.register(cmd)
    await dispatcher.dispatch(sender=DAVE, message="!callme Dave", group_id="g1")
    assert seen == []
    await dispatcher.dispatch(sender=DAVE, message="!callme That Guy", group_id="g1")
    assert names.label_for(DAVE) == "That Guy"


async def test_only_the_unnamed_are_told_how_to_set_a_name(cmd, names, tmp_path):
    predict = PredictCommand(PredictionStore(str(tmp_path / "p.db")), name_registry=names)
    tip = TipCommand(PortfolioStore(str(tmp_path / "p.db")), name_registry=names)
    due = time.strftime("%Y-%m-%d", time.localtime(time.time() + 9 * 86400))
    no_names = ContextPolicy(
        id=1, kind="group", key="g1", command_mode=MODE_DENY_LIST, commands=["name"],
    )

    async def replies(policy=None):
        return [
            (await predict.execute(_ctx(
                DAVE, f"AAPL above $200 by {due}", "predict", policy))).text,
            (await tip.execute(_ctx(DAVE, "1", "tip", policy))).text,
        ]

    assert all("...a3f9" in t and "`!name Dave`" in t for t in await replies())
    assert not any("!name" in t for t in await replies(no_names))
    await cmd.execute(_ctx(DAVE, "Dave"))
    assert not any("!name" in t for t in await replies())


async def test_results_use_the_name_someone_has_now(names, tmp_path):
    """The name saved with a prediction is the one from the day it was made"""
    store = PredictionStore(str(tmp_path / "p.db"))
    ids = [
        await store.create(
            user_hash=hash_phone(DAVE), user_label="...a3f9", group_id="g1",
            context_key="group:g1", claim="it happens", deadline_utc=time.time() - 60,
        )
        for _ in range(2)
    ]
    await names.set_name("Dave", phone=DAVE)

    resolve = ResolveCommand(store, name_registry=names, admin_numbers=[TAY])
    text = (await resolve.execute(_ctx(TAY, f"{ids[0]} right", "resolve"))).text
    assert "Dave's record: 1/1" in text

    sent = []

    class Signal:
        async def send_message(self, *, message, **kwargs):
            sent.append(message)

    resolver = PredictionResolver(
        store=store, provider_manager=None, signal_handler=Signal(), name_registry=names,
    )
    await resolver._post_resolution(await store.get(ids[0]), "right", "")
    assert "by Dave is in" in sent[0] and "a3f9" not in sent[0]

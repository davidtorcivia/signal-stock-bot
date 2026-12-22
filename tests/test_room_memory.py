"""The bot can see what it posted, look back through the chat, and isn't
handed its scheduler's prompts as if someone had said them."""

import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.bots import Bot
from src.chat_log import ChatLog, dispatch_chat_log
from src.commands.base import CommandResult
from src.commands.dispatcher import CommandDispatcher
from src.contexts.policy import ContextPolicy
from src.group_log import GroupMessageLog

from .ask_harness import Room

DAVE, MAYA, ROB = "+15550000001", "+15550000002", "+15550000003"


@pytest.fixture
async def room(tmp_path):
    room = Room(tmp_path, bot=Bot(id=1, slug="sigil", display_name="Sigil"))
    for phone, name in ((DAVE, "Dave"), (MAYA, "Maya"), (ROB, "Rob")):
        await room.names.set_name(name, phone=phone)
    room.ask.chat_log = ChatLog(room.log, room.store, name_registry=room.names)
    return room


async def look(room, asker=DAVE, **args):
    return await dispatch_chat_log(
        room.ask.chat_log, args, room.context(asker, "what did I miss?"),
    )


# --- chat_log ----------------------------------------------------------------


async def test_chat_from_before_the_last_answer_can_be_looked_up(room):
    await room.says(ROB, "gold beats stocks over ten years")
    await room.says(MAYA, "no chance, look at the S&P")
    await room.asks(DAVE, "who's right?")
    room.llm.replies = [("", [("chat_log", {"speaker": "Rob"})]), "Rob backed gold."]
    result = await room.asks(DAVE, "but over five years?")
    assert result.text == "Rob backed gold."
    assert "gold beats stocks" not in room.llm.prompt(-2)
    seen = room.llm.seen[-1][0][-1]["content"]
    assert "[Rob, " in seen and "gold beats stocks over ten years" in seen
    assert "S&P" not in seen


async def test_lookup_leaves_out_the_question_itself(room):
    await room.says(ROB, "lunch?")
    stamp = await room.says(DAVE, "what did I miss?")
    ctx = room.context(DAVE, "what did I miss?", message_timestamp=stamp)
    text = await dispatch_chat_log(room.ask.chat_log, {}, ctx)
    assert "lunch?" in text and "what did I miss" not in text


async def test_query_prefers_messages_with_every_word(room):
    await room.says(ROB, "NVDA is flat")
    await room.says(MAYA, "$NVDA earnings are Wednesday")
    text = await look(room, query="nvda earnings")
    assert "Wednesday" in text and "flat" not in text
    assert "flat" in await look(room, query="nvda dividends")


async def test_an_unknown_speaker_gets_the_names_there_are(room):
    await room.says(ROB, "hi")
    text = await look(room, speaker="Bob")
    assert "No messages from 'Bob'" in text and "Rob" in text


async def test_own_words_and_the_other_bots_are_told_apart(room):
    room.ask.chat_log.bots = SimpleNamespace(
        get_sync=lambda i: SimpleNamespace(display_name="Artaud"),
    )
    await room.log.append_bot(room.GROUP, "mine", bot_id=1)
    await room.log.append_bot(room.GROUP, "theirs", bot_id=2)
    everything = await look(room)
    assert "[you, " in everything and "[Bot: Artaud, " in everything
    for speaker in ("you", "yourself", "Sigil"):
        own = await look(room, speaker=speaker)
        assert "mine" in own and "theirs" not in own


async def test_lookup_respects_the_purge_and_the_group(room):
    await room.says(ROB, "before the purge")
    room.policy.purge_floor_at = time.time()
    await room.says(ROB, "after the purge")
    await room.log.append("another-group", MAYA, "somewhere else")
    text = await look(room, group_id="another-group")
    assert "after the purge" in text
    assert "before the purge" not in text and "somewhere else" not in text


async def test_lookup_is_bounded_and_says_so(room):
    for i in range(60):
        await room.says(ROB, f"message {i} " + "x" * 900)
    text = await look(room)
    assert len(text) < 10_000
    assert "of 60 messages" in text and "Call again with skip=" in text
    assert "message 59 " in text
    assert text.index("message 58 ") < text.index("message 59 ")
    assert len((await look(room, limit=3)).splitlines()) == 4


async def test_skip_reaches_the_messages_before_the_newest(room):
    await room.says(MAYA, "I'm engaged!!")
    for i in range(60):
        await room.says(ROB, f"message {i}")
    first = await look(room)
    assert "engaged" not in first and "skip=40 for the 21 before these" in first
    second = await look(room, skip=40)
    assert "engaged" in second and "message 19" in second
    assert "message 20" not in second and "Call again" not in second
    assert "Only 61 messages" in await look(room, skip=100)


@pytest.mark.parametrize("args", [
    {"hours": "soon", "limit": "lots"}, {"hours": -1, "limit": 0},
    {"hours": float("nan"), "limit": float("inf")}, {"query": "the"},
    {"speaker": None, "query": None}, {"limit": 0.5}, {"skip": "x"}, {"skip": -5},
])
async def test_odd_arguments_still_answer(room, args):
    await room.says(ROB, "the usual")
    assert "the usual" in await look(room, **args)


async def test_hours_that_reach_nothing_say_when_the_last_message_was(room):
    await room.says(ROB, "old news")
    with sqlite3.connect(room.log.db_path) as db:
        db.execute("UPDATE group_messages SET created_at = created_at - 7200")
    text = await look(room, hours=1)
    assert "old news" not in text and "No messages in the last 1 hours" in text
    assert "old news" in await look(room, hours=3)


@pytest.mark.parametrize("kind,key,recorded,offered", [
    ("group", "g1", 30, True),
    ("default", "default:group", 30, True),
    ("group", "g1", 0, False),
    ("dm", "+15550000001", 30, False),
    ("default", "default:dm", 30, False),
])
async def test_the_tool_is_offered_only_where_chat_is_recorded(
    room, kind, key, recorded, offered,
):
    room.store.set("group_context_messages", recorded)
    policy = ContextPolicy(id=1, kind=kind, key=key)
    names = {t["function"]["name"] for t in room.ask._collect_tools(policy) or []}
    assert ("chat_log" in names) is offered


async def test_a_dm_cannot_read_a_group(room):
    ctx = room.context(DAVE, "what did they say?")
    ctx.group_id = None
    await room.says(ROB, "group business")
    assert "group business" not in await dispatch_chat_log(room.ask.chat_log, {}, ctx)


# --- the bot's own posts --------------------------------------------------------


async def test_command_output_is_visible_to_the_next_question(room):
    await room.says(DAVE, "!tarot")
    await room.ask.record_post(room.GROUP, "You drew The Tower.", 1)
    await room.asks(DAVE, "what does that card mean?")
    prompt = room.llm.prompt()
    assert "You posted, " in prompt and "You drew The Tower." in prompt


async def test_an_ask_reply_is_not_shown_twice(room):
    room.llm.replies = ["Buy low."]
    result = await room.asks(DAVE, "any advice?")
    assert result.in_history
    await room.says(MAYA, "lol")
    await room.asks(DAVE, "and then?")
    assert room.llm.prompt().count("Buy low.") == 1


async def test_another_bots_post_is_labelled_as_its_own(room):
    room.ask.bot_registry = SimpleNamespace(
        get_sync=lambda i: SimpleNamespace(id=i, display_name="Artaud"),
        list_sync=lambda: [],
    )
    await room.ask.record_post(room.GROUP, "You drew The Fool.", 2)
    await room.asks(DAVE, "hm?")
    assert "Bot: Artaud, " in room.llm.prompt()
    assert "You posted" not in room.llm.prompt()


async def test_a_long_post_is_clipped_and_its_links_not_fetched(room):
    fetched = []

    async def expand(text):
        fetched.append(text)
        return text
    room.ask.enricher = SimpleNamespace(expand=expand)
    await room.ask.record_post(room.GROUP, "https://news.example " + "x" * 5000, 1)
    await room.asks(DAVE, "hm?")
    line = next(x for x in room.llm.prompt().splitlines() if "You posted" in x)
    assert len(line) < 700
    assert not [t for t in fetched if "news.example" in t]


async def test_nothing_is_recorded_while_group_context_is_off(room):
    room.store.set("group_context_messages", 0)
    await room.ask.record_post(room.GROUP, "hello", 1)
    assert await room.log.recent(room.GROUP, 10) == []


async def test_an_existing_log_gains_the_column(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE group_messages (id INTEGER PRIMARY KEY, group_id TEXT, "
            "sender TEXT, text TEXT, created_at REAL, bot_id INTEGER, message_ts INTEGER)"
        )
        db.execute(
            "INSERT INTO group_messages VALUES (1, 'g', '__bot__', 'hi', ?, 1, NULL)",
            (time.time(),),
        )
    log = GroupMessageLog(str(path))
    await log.append_bot("g", "a card", bot_id=1, in_history=False)
    assert [(r["text"], r["in_history"]) for r in await log.recent("g", 5)] == [
        ("hi", True), ("a card", False),
    ]


def test_only_the_part_of_a_chain_that_ask_did_not_write_is_noted():
    merge = CommandDispatcher._merge_results
    asked = CommandResult(text="asked", in_history=True)
    card, failed = CommandResult.ok("The Tower"), CommandResult.error("nope")
    assert merge(None, [card, asked, failed]).unrecorded_text() == "The Tower"
    assert merge(None, [asked]).unrecorded_text() == ""
    assert (card.unrecorded_text(), failed.unrecorded_text()) == ("The Tower", "")


# --- scheduled runs -----------------------------------------------------------


async def test_a_check_in_that_traded_nothing_leaves_no_trace(room):
    room.llm.replies = ["Sitting this one out."]
    ctx = room.context(
        "+15559999999", "It's 12:30 ET, check in.", message_timestamp=None,
        automation_source="cron", history_text="[scheduled portfolio check: midday]",
    )
    assert (await room.ask.execute(ctx)).text == "Sitting this one out."
    assert await room.turns() == []
    assert await room.log.recent(room.GROUP, 10) == []


async def test_a_scheduled_post_is_kept_without_its_instructions(room):
    room.llm.replies = ["Bought 10 NVDA."]
    ctx = room.context(
        "+15559999999", "It's 12:30 ET, check in.", message_timestamp=None,
        automation_source="cron", history_text="[scheduled portfolio check: midday]",
    )
    ctx.portfolio_mutation_count = 1
    await room.ask.execute(ctx)
    assert await room.turns() == [
        ("user", "[scheduled portfolio check: midday]"),
        ("assistant", "Bought 10 NVDA."),
    ]
    await room.asks(DAVE, "why did you buy that?")
    prompt = room.llm.prompt()
    assert "Bought 10 NVDA." in prompt
    assert "check in" not in prompt and "9999" not in prompt


def scheduled(room):
    return room.context(
        "+15559999999", "Write the pre-market note.", message_timestamp=None,
        history_text="[scheduled post: Pre-market]",
    )


async def test_a_scheduled_post_sees_the_newest_message(room):
    await room.says(MAYA, "please don't buy anything today")
    await room.ask.execute(scheduled(room))
    assert "please don't buy anything today" in room.llm.prompt()


async def test_what_was_said_during_a_scheduled_post_reaches_the_next_answer(room):
    await room.says(ROB, "morning all")
    say = room.llm.chat_messages

    async def slow(*args, **kwargs):
        await room.says(MAYA, "I'm selling my NVDA at the open")
        return await say(*args, **kwargs)
    room.llm.chat_messages = slow
    await room.ask.execute(scheduled(room))
    room.llm.chat_messages = say
    await room.asks(DAVE, "was that a bad idea?")
    prompt = room.llm.prompt()
    assert "I'm selling my NVDA at the open" in prompt
    assert "morning all" not in prompt


async def test_posts_already_seen_are_not_shown_to_every_scheduled_run(room):
    await room.says(ROB, "have a good weekend")
    for day in ("Sat", "Sun", "Mon"):
        await room.ask.record_post(room.GROUP, f"{day} tarot", 1)
        await room.ask.execute(scheduled(room))
    prompt = room.llm.prompt()
    assert "Mon tarot" in prompt and "Sat tarot" not in prompt
    await room.asks(DAVE, "thoughts?")
    assert "tarot" not in room.llm.prompt()


async def test_why_an_order_failed_stays_in_the_conversation(room):
    from src.paper_portfolio_orders import OrdersWorker
    worker = OrdersWorker(
        store=None, executor=None, ask_command=room.ask,
        signal_handler=SimpleNamespace(send_message=AsyncMock()),
        context_registry=SimpleNamespace(
            get_by_key=AsyncMock(return_value=room.policy),
        ),
        bot_registry=SimpleNamespace(get_sync=lambda bot_id: room.bot),
    )
    room.policy.allows_command = lambda name: True
    room.llm.replies = ["My Apple bid got rejected."]
    await worker._fire_bot_reaction(f"group:{room.GROUP}@bot:1", [SimpleNamespace(
        id=1, status="failed", kind="limit", side="buy", ticker="AAPL",
        trigger_price=240.0, fill_note="Insufficient cash", reason="cheap",
    )])
    await room.asks(MAYA, "why was it rejected?")
    prompt = room.llm.prompt()
    assert "Executor said: Insufficient cash" in prompt
    assert "This is your moment" not in prompt

    # Another bot in the group must not take the order for its own.
    room.bot = Bot(id=2, slug="artaud", display_name="Artaud")
    for question in ("a poem please", "did your order for Apple fill?"):
        await room.asks(MAYA, question)
        assert "resting orders" not in room.llm.prompt()
    assert "a poem please" in room.llm.prompt()
    turns = await room.history.turns_to_summarize(f"group:{room.GROUP}", 0, 0, bot_id=2)
    assert not any("resting orders" in t["content"] for t in turns)


# --- where posts are recorded ---------------------------------------------------


async def test_a_scheduled_draw_is_recorded():
    from src.daily_oracle import DailyOracleWorker
    worker = DailyOracleWorker.__new__(DailyOracleWorker)
    sender = SimpleNamespace(send_message=AsyncMock())
    worker.ask = SimpleNamespace(record_post=AsyncMock())
    worker.bot_name = "Sigil"
    worker._sender_for = lambda policy: sender
    worker._resolve_bot = lambda policy: SimpleNamespace(id=7)
    oracle = SimpleNamespace(id=1, kind="tarot", label="")
    assert await worker._post_command_result(CommandResult.ok("The Tower"), oracle, "g1")
    group, text, bot_id = worker.ask.record_post.call_args.args
    assert (group, bot_id) == ("g1", 7) and "The Tower" in text


async def test_the_public_digest_cannot_read_the_group(room):
    from src.daily_oracle import DailyOracleWorker
    worker = DailyOracleWorker.__new__(DailyOracleWorker)
    seen = []

    async def run(*, caller_ctx, **kwargs):
        seen.append(caller_ctx)
    worker.wsb_service = SimpleNamespace(run=run)
    worker.bot_name = worker.bot_phone = "Sigil"
    worker._resolve_bot = lambda policy: None
    worker._deep_think_for = lambda bot: object()
    await room.says(ROB, "between us, I got laid off")
    await worker._produce_wsb(room.policy, room.GROUP)
    ctx = seen[0]
    assert room.ask.chat_log.allows(room.policy)
    assert not room.ask.chat_log.allows(ctx.policy)
    assert "laid off" not in await dispatch_chat_log(room.ask.chat_log, {}, ctx)
    assert ctx.policy.allows_command("price")


async def test_a_verdict_and_a_fallback_order_notice_are_recorded(room):
    from src.paper_portfolio_orders import OrdersWorker
    from src.predictions_resolver import PredictionResolver
    sender = SimpleNamespace(send_message=AsyncMock())
    resolver = PredictionResolver(
        store=None, provider_manager=None, signal_handler=sender,
        note_post=room.ask.record_post,
    )
    await resolver._post(SimpleNamespace(id=4, group_id=room.GROUP), "#4 is WRONG")
    orders = OrdersWorker(
        store=None, executor=None, signal_handler=sender, ask_command=room.ask,
    )
    await orders._send_to_context(f"group:{room.GROUP}@bot:1", "Filled: 10 NVDA")
    sender.send_message.side_effect = OSError
    await orders._send_to_context(f"group:{room.GROUP}@bot:1", "never sent")
    rows = await room.log.recent(room.GROUP, 10)
    assert [r["text"] for r in rows] == ["#4 is WRONG", "Filled: 10 NVDA"]


async def test_a_group_price_alert_is_recorded(monkeypatch):
    from src import main
    alert = {
        "id": 1, "symbol": "NVDA", "condition": "above", "target_value": 100,
        "user_phone": DAVE,
    }
    alerts = SimpleNamespace(
        get_all_active_alerts=AsyncMock(
            return_value=[{**alert, "group_id": "g1"}, {**alert, "group_id": None}],
        ),
        trigger_alert=AsyncMock(),
    )
    quotes = SimpleNamespace(get_quote=AsyncMock(
        return_value=SimpleNamespace(price=200.0, change_percent=1.0),
    ))
    note = AsyncMock()
    monkeypatch.setattr(main.asyncio, "sleep", AsyncMock(side_effect=main.asyncio.CancelledError))
    with pytest.raises(main.asyncio.CancelledError):
        await main._alert_worker(
            alerts, quotes, SimpleNamespace(send_message=AsyncMock()), note,
        )
    note.assert_awaited_once()
    assert note.call_args.args[0] == "g1" and "NVDA is above" in note.call_args.args[1]

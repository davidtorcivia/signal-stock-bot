"""Feedback archive: append-only capture of Artaud's exchanges, plus the
reactions and quotes on his messages.

Runs the real SignalHandlerPool, CommandDispatcher and BotRegistry against
a fake signal-cli REST API (as test_e2e_signal does) whose /v2/send hands
back a fresh timestamp per message, so reactions and quotes can name the
bot message they target exactly as Signal does. Artaud is the group's
default bot here and Sigil answers DMs; only Artaud is archived.
"""

import asyncio
import shutil
import sqlite3
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import aiosqlite
import pytest
from aiohttp import web
from flask import Flask

from src.bots.models import Bot
from src.bots.registry import BotRegistry
from src.commands.base import BaseCommand, CommandResult
from src.commands.dispatcher import CommandDispatcher
from src.contexts import ContextPolicy, ContextRegistry
from src.database import hash_phone
from src.feedback_archive import (
    FOLLOWUP_MAX,
    FOLLOWUP_WINDOW_SECONDS,
    FeedbackArchive,
    archive_slugs,
    backfill,
    ensure_schema,
    resolve_bot_ids,
)
from src.group_log import GroupMessageLog
from src.llm.history import ConversationHistory
from src.signal.pool import SignalHandlerPool

SIGIL, ARTAUD = "+15550000001", "+15550000002"
USER, OTHER_USER = "+15559990000", "+15559991111"
GROUP = "Z3JvdXA="
ARTAUD_ID = 2  # what the bots table assigns in the backfill fixtures


def ident(phone: str) -> str:
    """The sender id the handler keys people by (their sourceUuid)."""
    return f"uuid-{phone}"


class WhoCommand(BaseCommand):
    name = "who"
    description = "Say which bot answered."
    usage = "!who"

    async def execute(self, ctx):
        return CommandResult.ok(f"this is {ctx.bot.slug}")


@pytest.fixture
async def signal_api():
    sent = []

    async def send(request):
        sent.append(await request.json())
        # signal-cli-rest-api answers with a list holding the timestamp as a string.
        return web.json_response([{"timestamp": str(9_000 + len(sent))}], status=201)

    async def anything_else(request):
        return web.json_response([])

    app = web.Application()
    app.router.add_post("/v2/send", send)
    app.router.add_route("*", "/{tail:.*}", anything_else)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    yield SimpleNamespace(url=f"http://127.0.0.1:{port}", sent=sent)
    await runner.cleanup()


@pytest.fixture
async def bot(tmp_path, signal_api):
    db = str(tmp_path / "bot.db")
    registry = BotRegistry(db)
    registry.warm_sync()
    # Artaud takes the group default first: the registry refuses a save
    # that would leave groups without one.
    await registry.upsert(Bot(
        id=None, slug="artaud", display_name="Artaud", aliases=["artaud"],
        signal_phone=ARTAUD, default_for_group=True,
    ))
    sigil = registry.get_by_slug_sync("sigil")
    await registry.upsert(replace(
        sigil, signal_phone=SIGIL, default_for_dm=True, default_for_group=False,
    ))
    dispatcher = CommandDispatcher(bot_registry=registry)
    dispatcher.register(WhoCommand())
    dispatcher.archive = FeedbackArchive(
        db, bot_ids=resolve_bot_ids(registry, None),
    )
    pool = SignalHandlerPool(
        default_api_url=signal_api.url, default_phone=SIGIL,
        dispatcher=dispatcher, bot_registry=registry,
    )
    dispatcher.signal_pool = pool
    pool.build()
    ts = [1_000]

    async def deliver(data, *, sender, phones, copies=1):
        """Deliver one envelope to each handler in `phones`, `copies` times
        (signal-api posts every envelope over the webhook and the websocket)."""
        ts[0] += 1
        data = {"timestamp": ts[0], **data}
        envelope = {
            "source": sender, "sourceNumber": sender,
            "sourceUuid": ident(sender), "timestamp": ts[0],
            "dataMessage": data,
        }
        for _ in range(copies):
            for phone in phones:
                await pool.for_phone(phone).handle_webhook({"envelope": envelope})
        await dispatcher.archive.drain()
        return ts[0]

    async def say(text, *, sender=USER, quote=None):
        """A group message. Artaud is the group default, so his handler
        owns every group envelope."""
        data = {"message": text, "groupInfo": {"groupId": GROUP}}
        if quote:
            data["quote"] = quote
        return await deliver(data, sender=sender, phones=(ARTAUD,))

    async def dm(phone, text, *, sender=USER):
        return await deliver({"message": text}, sender=sender, phones=(phone,))

    async def react(target_ts, emoji="😂", *, sender=USER, author=ARTAUD,
                    remove=False, copies=1, group=True):
        data = {
            "message": None,
            "reaction": {
                "emoji": emoji, "targetAuthor": author,
                "targetAuthorNumber": author,
                "targetSentTimestamp": target_ts, "isRemove": remove,
            },
        }
        if group:
            data["groupInfo"] = {"groupId": GROUP}
        return await deliver(
            data, sender=sender, phones=(SIGIL, ARTAUD), copies=copies,
        )

    async def rows(table, where="1=1", params=()):
        async with aiosqlite.connect(db) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                f"SELECT * FROM {table} WHERE {where} ORDER BY id", params,
            )
            return [dict(r) for r in await cursor.fetchall()]

    yield SimpleNamespace(
        db=db, archive=dispatcher.archive, dispatcher=dispatcher,
        registry=registry, say=say, dm=dm, react=react, rows=rows,
        sends=lambda: [(s["number"], s["message"]) for s in signal_api.sent],
    )
    for phone in (SIGIL, ARTAUD):
        await pool.for_phone(phone).close()


def test_archived_bots_default_to_artaud():
    assert archive_slugs(None) == ["artaud"]
    assert archive_slugs(" Artaud, sigil ") == ["artaud", "sigil"]


async def test_artaud_reply_is_archived_with_its_trigger(bot):
    trigger_ts = await bot.say("!who")
    assert bot.sends() == [(ARTAUD, "this is artaud")]

    human, reply = await bot.rows("archive_messages")
    # Not addressed (Artaud answered as the group default), so the human
    # line is stored with the reply rather than on arrival.
    assert human["role"] == "user" and human["text"] == "!who"
    assert human["signal_ts"] == trigger_ts
    assert human["sender_hash"] == hash_phone(ident(USER))
    assert human["sender_tail"] == ident(USER)[-4:]
    assert human["created_at"] < reply["created_at"]

    artaud = bot.registry.get_by_slug_sync("artaud")
    assert reply["role"] == "bot" and reply["bot_id"] == artaud.id
    assert reply["text"] == "this is artaud"
    assert reply["signal_ts"] == 9_001  # what /v2/send answered
    assert reply["bot_phone"] == ARTAUD
    assert reply["context_key"] == f"group:{GROUP}"
    assert reply["kind"] == "reply"
    assert reply["trigger_ts"] == trigger_ts
    assert reply["trigger_text"] == "!who"
    assert reply["trigger_message_id"] == human["id"]
    assert reply["sender_hash"] == hash_phone(ident(USER))


async def test_sigil_reply_and_reactions_on_it_are_not_archived(bot):
    await bot.dm(SIGIL, "!who")
    assert bot.sends() == [(SIGIL, "this is sigil")]
    await bot.react(9_001, author=SIGIL, group=False)

    assert await bot.rows("archive_messages") == []
    assert await bot.rows("archive_feedback") == []


async def test_unrelated_chatter_is_not_archived(bot):
    # A chat where Artaud never spoke, and a DM to Sigil.
    await bot.say("anyone watching the game")
    await bot.say("yeah", sender=OTHER_USER)
    await bot.dm(SIGIL, "hey")
    assert await bot.rows("archive_messages") == []


async def test_messages_addressed_to_artaud_are_archived(bot):
    await bot.say("artaud what do you make of this")
    await bot.dm(ARTAUD, "you there?")
    texts = [r["text"] for r in await bot.rows("archive_messages", "role = 'user'")]
    assert texts == ["artaud what do you make of this", "you there?"]


async def test_followups_inside_the_window_are_archived(bot):
    await bot.say("!who")
    reply = (await bot.rows("archive_messages", "role = 'bot'"))[0]
    for i in range(FOLLOWUP_MAX + 2):
        await bot.say(f"follow-up {i}", sender=OTHER_USER)

    texts = [r["text"] for r in await bot.rows(
        "archive_messages", "role = 'user' AND id > ?", (reply["id"],),
    )]
    assert texts == [f"follow-up {i}" for i in range(FOLLOWUP_MAX)]
    fb = await bot.archive.feedback_for(reply["id"])
    assert [m["text"] for m in fb["followups"]] == texts


async def test_followups_stop_when_the_window_closes(tmp_path):
    archive = FeedbackArchive(str(tmp_path / "bot.db"), bot_ids={ARTAUD_ID})
    ctx = f"group:{GROUP}"
    t0 = time.time() - 3600
    await archive.record_bot_message(
        context_key=ctx, group_id=GROUP, bot_id=ARTAUD_ID, text="hm",
        signal_ts=5, created_at=t0,
    )
    kept = await archive.record_human_message(
        context_key=ctx, group_id=GROUP, sender=USER, text="inside",
        signal_ts=6, created_at=t0 + 60,
    )
    late = await archive.record_human_message(
        context_key=ctx, group_id=GROUP, sender=USER, text="too late",
        signal_ts=7, created_at=t0 + FOLLOWUP_WINDOW_SECONDS + 1,
    )
    assert kept is not None and late is None


async def test_reaction_links_to_the_artaud_message(bot):
    await bot.say("!who")
    reply = (await bot.rows("archive_messages", "role = 'bot'"))[0]

    # Both bot accounts get a copy, each over webhook and websocket.
    await bot.react(reply["signal_ts"], "😂", copies=2)
    await bot.react(reply["signal_ts"], "😂", remove=True)

    added, removed = await bot.rows("archive_feedback")
    for row in (added, removed):
        assert row["kind"] == "reaction" and row["emoji"] == "😂"
        assert row["target_message_id"] == reply["id"]
        assert row["target_bot_id"] == reply["bot_id"]
        assert row["actor_hash"] == hash_phone(ident(USER))
    assert (added["is_remove"], removed["is_remove"]) == (0, 1)

    fb = await bot.archive.feedback_for(reply["id"])
    assert [r["is_remove"] for r in fb["reactions"]] == [0, 1]


async def test_reactions_from_bots_and_on_human_messages_are_skipped(bot):
    human_ts = await bot.say("!who")
    reply = (await bot.rows("archive_messages", "role = 'bot'"))[0]

    await bot.react(reply["signal_ts"], "👍", sender=SIGIL)
    await bot.react(human_ts, "👍", sender=OTHER_USER, author=USER)

    assert await bot.rows("archive_feedback") == []


async def test_quote_reply_links_to_the_artaud_message(bot):
    await bot.say("!who")
    reply = (await bot.rows("archive_messages", "role = 'bot'"))[0]

    await bot.say("ha, fair", quote={
        "id": reply["signal_ts"], "author": ARTAUD, "authorNumber": ARTAUD,
        "text": "this is artaud",
    })

    quote, = await bot.rows("archive_feedback")
    quoting = (await bot.rows("archive_messages", "text = 'ha, fair'"))[0]
    assert quote["kind"] == "quote"
    assert quote["target_message_id"] == reply["id"]
    assert quote["target_ts"] == reply["signal_ts"]
    assert quote["reply_message_id"] == quoting["id"]
    assert quote["text"] == "ha, fair"
    assert quoting["quote_ts"] == reply["signal_ts"]

    fb = await bot.archive.feedback_for(reply["id"])
    assert [q["id"] for q in fb["quotes"]] == [quote["id"]]


async def test_broken_archive_never_touches_the_reply(bot, tmp_path):
    # A directory where the DB file should be: every write fails.
    bot.dispatcher.archive.db_path = tmp_path
    await bot.say("!who")
    await bot.react(9_001)
    assert bot.sends() == [(ARTAUD, "this is artaud")]


async def test_rolling_prunes_leave_the_archive_alone(tmp_path):
    db = str(tmp_path / "bot.db")
    archive = FeedbackArchive(db, bot_ids={ARTAUD_ID})
    old = time.time() - 30 * 86400  # far past the 7-day retention
    ctx = f"group:{GROUP}"
    await archive.record_bot_message(
        context_key=ctx, group_id=GROUP, bot_id=ARTAUD_ID, text="old answer",
        signal_ts=2, trigger_sender=USER, trigger_ts=1,
        trigger_text="old question", created_at=old,
    )

    history = ConversationHistory(db, turns_per_user=1)
    group_log = GroupMessageLog(db)
    await group_log.append(GROUP, USER, "seed")
    async with aiosqlite.connect(db) as conn:
        await conn.execute("UPDATE group_messages SET created_at = ?", (old,))
        await conn.commit()
    # Every append runs the row-cap and age purges; then the two clears.
    for i in range(5):
        await history.append(ctx, "user", f"q{i}", bot_id=ARTAUD_ID)
        await history.append(ctx, "assistant", f"a{i}", bot_id=ARTAUD_ID)
    await group_log.append(GROUP, USER, "fresh")
    await group_log.append_bot(GROUP, "fresh reply", bot_id=ARTAUD_ID)
    await group_log.clear_bot_rows(GROUP)
    await history.clear(ctx)

    async with aiosqlite.connect(db) as conn:
        texts = [r[0] for r in await (await conn.execute(
            "SELECT text FROM group_messages")).fetchall()]
        archived = [r[0] for r in await (await conn.execute(
            "SELECT text FROM archive_messages ORDER BY id")).fetchall()]
    assert texts == ["fresh"]  # the backdated row was pruned
    assert archived == ["old question", "old answer"]


async def test_clear_context_only_removes_that_chat(tmp_path):
    archive = FeedbackArchive(str(tmp_path / "bot.db"), bot_ids={ARTAUD_ID})
    for ctx in ("group:A", "group:B"):
        await archive.record_bot_message(
            context_key=ctx, group_id=ctx[6:], bot_id=ARTAUD_ID, text="hi",
            signal_ts=7,
        )
        await archive.record_reaction(
            context_key=ctx, group_id=ctx[6:], reactor=USER, emoji="👍",
            target_ts=7, event_ts=8,
        )
    assert await archive.clear_context("group:A") == 1
    async with aiosqlite.connect(archive.db_path) as conn:
        for table in ("archive_messages", "archive_feedback"):
            keys = [r[0] for r in await (await conn.execute(
                f"SELECT context_key FROM {table}")).fetchall()]
            assert keys == ["group:B"]


@pytest.fixture
def bg_loop():
    """The admin blueprint runs coroutines on the bot's own loop thread."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def test_admin_purge_keeps_the_archive(tmp_path, bg_loop):
    from src.admin.blueprint import create_admin_blueprint
    from src.settings_store import SettingsStore

    def run(coro):
        return asyncio.run_coroutine_threadsafe(coro, bg_loop).result(10)

    db = str(tmp_path / "bot.db")
    registry = ContextRegistry(db)
    context_id = run(registry.upsert(
        ContextPolicy(id=None, kind="group", key="A", label="A"),
    ))
    archive = FeedbackArchive(db, bot_ids={ARTAUD_ID})
    for ctx in ("group:A", "group:B"):
        run(archive.record_bot_message(
            context_key=ctx, group_id=ctx[6:], bot_id=ARTAUD_ID, text="hi",
            signal_ts=7,
        ))

    app = Flask(__name__)
    app.secret_key = "t"
    create_admin_blueprint(
        app=app, password_hash=b"x", settings_store=SettingsStore(db),
        signal_handler=None, loop=bg_loop, admin_phone="+1",
        context_registry=registry, dispatcher=SimpleNamespace(archive=archive),
    )
    client = app.test_client()
    from tests.admin_login import log_in
    log_in(client, csrf_token="tok")
    resp = client.post(
        f"/admin/contexts/{context_id}/purge", data={"csrf_token": "tok"},
    )
    assert resp.status_code == 302 and "login" not in resp.location

    conn = sqlite3.connect(db)
    keys = sorted(r[0] for r in conn.execute("SELECT context_key FROM archive_messages"))
    conn.close()
    assert keys == ["group:A", "group:B"]   # training data survives a purge


async def _exchange(history, group_log, *, bot_id, question, answer, ts):
    """One exchange as the live bot stores it: the human line in
    group_messages and as a user turn (same Signal timestamp), the reply
    as an assistant turn and as a __bot__ group row (same text)."""
    ctx = f"group:{GROUP}"
    await group_log.append(GROUP, USER, question, message_ts=ts)
    user_id = await history.append(
        ctx, "user", question, user_hash=hash_phone(USER),
        sender_tail=USER[-4:], bot_id=bot_id, source_message_ts=ts,
    )
    await history.append(
        ctx, "assistant", answer, user_hash=hash_phone(USER),
        sender_tail=USER[-4:], bot_id=bot_id, parent_turn_ref=f"h{user_id}",
    )
    await group_log.append_bot(GROUP, answer, bot_id=bot_id)


async def _seed_rolling_tables(db: str) -> None:
    """A Sigil exchange, an Artaud exchange, one follow-up inside his
    window and one long after it."""
    history = ConversationHistory(db, turns_per_user=10)
    group_log = GroupMessageLog(db)
    await _exchange(history, group_log, bot_id=1, question="sigil, MU?",
                    answer="Down 3%.", ts=4241)
    await _exchange(history, group_log, bot_id=ARTAUD_ID,
                    question="what is MU doing", answer="Bleeding.", ts=4242)
    await group_log.append(GROUP, OTHER_USER, "lol", message_ts=4243)
    await group_log.append(GROUP, OTHER_USER, "next day", message_ts=4244)
    async with aiosqlite.connect(db) as conn:
        await conn.execute(
            "UPDATE group_messages SET created_at = created_at + ? "
            "WHERE text = 'next day'", (FOLLOWUP_WINDOW_SECONDS + 60,),
        )
        await conn.commit()


async def test_backfill_keeps_only_artaud_exchanges_and_is_idempotent(tmp_path):
    live = str(tmp_path / "watchlist.db")
    await _seed_rolling_tables(live)
    backup = str(tmp_path / "backup.db")
    shutil.copy(live, backup)  # a snapshot holding the same window

    conn = sqlite3.connect(live)
    ensure_schema(conn)
    first = backfill(conn, [live, backup], {ARTAUD_ID})
    conn.commit()
    again = backfill(conn, [backup, live], {ARTAUD_ID})
    conn.commit()

    assert first["inserted"] == 3 and first["replies"] == 1
    assert again["inserted"] == 0
    rows = conn.execute(
        "SELECT role, bot_id, text, signal_ts, turn_ref, group_ref, "
        "trigger_message_id, trigger_ts, trigger_text, id "
        "FROM archive_messages ORDER BY created_at, id"
    ).fetchall()
    conn.close()
    assert [r[2] for r in rows] == ["what is MU doing", "Bleeding.", "lol"]
    human, reply, _ = rows
    assert human[:4] == ("user", None, "what is MU doing", 4242)
    assert human[4] and human[5]  # both rolling-table copies folded in
    assert reply[:3] == ("bot", ARTAUD_ID, "Bleeding.")
    assert reply[4] and reply[5]
    assert reply[6] == human[9]  # linked to the message it answered
    assert reply[7:9] == (4242, "what is MU doing")


async def test_backfill_leaves_out_notes_of_what_the_bot_posted(tmp_path):
    db = str(tmp_path / "watchlist.db")
    await _seed_rolling_tables(db)
    await GroupMessageLog(db).append_bot(
        GROUP, "the start of a long card", bot_id=ARTAUD_ID, in_history=False,
    )
    conn = sqlite3.connect(db)
    ensure_schema(conn)
    assert backfill(conn, [db], {ARTAUD_ID})["replies"] == 1
    conn.close()


async def test_backfill_folds_into_rows_captured_live(tmp_path):
    db = str(tmp_path / "watchlist.db")
    await _seed_rolling_tables(db)
    archive = FeedbackArchive(db, bot_ids={ARTAUD_ID})
    await archive.record_bot_message(
        context_key=f"group:{GROUP}", group_id=GROUP, bot_id=ARTAUD_ID,
        text="Bleeding.", signal_ts=9_001, trigger_sender=USER,
        trigger_ts=4242, trigger_text="what is MU doing",
    )

    conn = sqlite3.connect(db)
    stats = backfill(conn, [db], {ARTAUD_ID})
    conn.commit()
    count, with_refs = conn.execute(
        "SELECT COUNT(*), SUM(turn_ref IS NOT NULL) FROM archive_messages "
        "WHERE text != 'lol'"
    ).fetchone()
    conn.close()
    assert stats["inserted"] == 1  # just the follow-up
    assert (count, with_refs) == (2, 2)


def test_sent_timestamp_reads_the_real_send_response():
    from src.signal.handler import sent_timestamp
    # what signal-cli-rest-api 0.101 actually returns
    assert sent_timestamp([{"timestamp": "1794178532040"}]) == 1794178532040
    assert sent_timestamp({"timestamp": 17}) == 17
    assert sent_timestamp([]) is None
    assert sent_timestamp({}) is None

"""Feedback archive: append-only capture of messages, reactions and quotes.

Runs the real SignalHandlerPool, CommandDispatcher and BotRegistry against
a fake signal-cli REST API (as test_e2e_signal does) whose /v2/send hands
back a fresh timestamp per message, so reactions and quotes can name the
bot message they target exactly as Signal does.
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

from src.bots.registry import BotRegistry
from src.bots.models import Bot
from src.commands.base import BaseCommand, CommandResult
from src.commands.dispatcher import CommandDispatcher
from src.contexts import ContextPolicy, ContextRegistry
from src.database import hash_phone
from src.feedback_archive import FeedbackArchive, backfill_from_db, ensure_schema
from src.group_log import GroupMessageLog
from src.llm.history import ConversationHistory
from src.signal.pool import SignalHandlerPool

SIGIL, ARTAUD = "+15550000001", "+15550000002"
USER, OTHER_USER = "+15559990000", "+15559991111"
GROUP = "Z3JvdXA="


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
        # signal-cli returns the sent message's timestamp as a string.
        return web.json_response({"timestamp": str(9_000 + len(sent))}, status=201)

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
    sigil = registry.get_by_slug_sync("sigil")
    await registry.upsert(replace(
        sigil, signal_phone=SIGIL, default_for_dm=True, default_for_group=True,
    ))
    await registry.upsert(Bot(
        id=None, slug="artaud", display_name="Artaud", aliases=["artaud"],
        signal_phone=ARTAUD,
    ))
    dispatcher = CommandDispatcher(bot_registry=registry)
    dispatcher.register(WhoCommand())
    dispatcher.archive = FeedbackArchive(db)
    pool = SignalHandlerPool(
        default_api_url=signal_api.url, default_phone=SIGIL,
        dispatcher=dispatcher, bot_registry=registry,
    )
    dispatcher.signal_pool = pool
    pool.build()
    ts = [1_000]

    async def deliver(data, *, sender=USER, phones=(SIGIL,), copies=1):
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
        data = {"message": text, "groupInfo": {"groupId": GROUP}}
        if quote:
            data["quote"] = quote
        return await deliver(data, sender=sender)

    async def react(target_ts, emoji="😂", *, sender=USER, author=SIGIL,
                    remove=False, copies=1, phones=(SIGIL, ARTAUD)):
        return await deliver({
            "message": None,
            "groupInfo": {"groupId": GROUP},
            "reaction": {
                "emoji": emoji, "targetAuthor": author,
                "targetAuthorNumber": author,
                "targetSentTimestamp": target_ts, "isRemove": remove,
            },
        }, sender=sender, phones=phones, copies=copies)

    async def rows(table, where="1=1", params=()):
        async with aiosqlite.connect(db) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                f"SELECT * FROM {table} WHERE {where} ORDER BY id", params,
            )
            return [dict(r) for r in await cursor.fetchall()]

    yield SimpleNamespace(
        db=db, archive=dispatcher.archive, dispatcher=dispatcher,
        registry=registry, say=say, react=react, rows=rows,
        sends=lambda: [(s["number"], s["message"]) for s in signal_api.sent],
    )
    for phone in (SIGIL, ARTAUD):
        await pool.for_phone(phone).close()


async def test_bot_reply_is_archived_with_its_signal_timestamp(bot):
    trigger_ts = await bot.say("!who")
    assert bot.sends() == [(SIGIL, "this is sigil")]

    human, reply = await bot.rows("archive_messages")
    assert human["role"] == "user" and human["text"] == "!who"
    assert human["signal_ts"] == trigger_ts
    assert human["sender_hash"] == hash_phone(ident(USER))
    assert human["sender_tail"] == ident(USER)[-4:]
    assert human["context_key"] == f"group:{GROUP}"

    sigil = bot.registry.get_by_slug_sync("sigil")
    assert reply["role"] == "bot" and reply["bot_id"] == sigil.id
    assert reply["text"] == "this is sigil"
    assert reply["signal_ts"] == 9_001  # what /v2/send answered
    assert reply["bot_phone"] == SIGIL
    assert reply["context_key"] == f"group:{GROUP}"
    assert reply["kind"] == "reply"
    assert reply["trigger_ts"] == trigger_ts
    assert reply["trigger_text"] == "!who"
    assert reply["trigger_message_id"] == human["id"]
    assert reply["sender_hash"] == hash_phone(ident(USER))


async def test_reaction_links_to_the_bot_message(bot):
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

    await bot.react(reply["signal_ts"], "👍", sender=ARTAUD)
    await bot.react(human_ts, "👍", sender=OTHER_USER, author=USER)

    assert await bot.rows("archive_feedback") == []


async def test_quote_reply_links_to_the_bot_message(bot):
    await bot.say("!who")
    reply = (await bot.rows("archive_messages", "role = 'bot'"))[0]

    await bot.say("ha, fair", quote={
        "id": reply["signal_ts"], "author": SIGIL, "authorNumber": SIGIL,
        "text": "this is sigil",
    })
    await bot.say("anyway", sender=OTHER_USER)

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
    # Engagement window: the human messages after the reply, in order.
    assert [m["text"] for m in fb["followups"]] == ["ha, fair", "anyway"]


async def test_broken_archive_never_touches_the_reply(bot, tmp_path):
    # A directory where the DB file should be: every write fails.
    bot.dispatcher.archive.db_path = tmp_path
    await bot.say("!who")
    await bot.react(9_001)
    assert bot.sends() == [(SIGIL, "this is sigil")]


async def test_rolling_prunes_leave_the_archive_alone(tmp_path):
    db = str(tmp_path / "bot.db")
    archive = FeedbackArchive(db)
    old = time.time() - 30 * 86400  # far past the 7-day retention
    ctx = f"group:{GROUP}"
    await archive.record_human_message(
        context_key=ctx, group_id=GROUP, sender=USER, text="old question",
        signal_ts=1, created_at=old,
    )
    await archive.record_bot_message(
        context_key=ctx, group_id=GROUP, bot_id=2, text="old answer",
        signal_ts=2, created_at=old,
    )

    history = ConversationHistory(db, turns_per_user=1)
    group_log = GroupMessageLog(db)
    await group_log.append(GROUP, USER, "seed")
    async with aiosqlite.connect(db) as conn:
        await conn.execute("UPDATE group_messages SET created_at = ?", (old,))
        await conn.commit()
    # Every append runs the row-cap and age purges; then the two clears.
    for i in range(5):
        await history.append(ctx, "user", f"q{i}", bot_id=2)
        await history.append(ctx, "assistant", f"a{i}", bot_id=2)
    await group_log.append(GROUP, USER, "fresh")
    await group_log.append_bot(GROUP, "fresh reply", bot_id=2)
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
    archive = FeedbackArchive(str(tmp_path / "bot.db"))
    for ctx in ("group:A", "group:B"):
        await archive.record_bot_message(
            context_key=ctx, group_id=ctx[6:], bot_id=2, text="hi", signal_ts=7,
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


def test_admin_purge_clears_the_chat_from_the_archive(tmp_path, bg_loop):
    from src.admin.blueprint import create_admin_blueprint
    from src.settings_store import SettingsStore

    def run(coro):
        return asyncio.run_coroutine_threadsafe(coro, bg_loop).result(10)

    db = str(tmp_path / "bot.db")
    registry = ContextRegistry(db)
    context_id = run(registry.upsert(
        ContextPolicy(id=None, kind="group", key="A", label="A"),
    ))
    archive = FeedbackArchive(db)
    for ctx in ("group:A", "group:B"):
        run(archive.record_bot_message(
            context_key=ctx, group_id=ctx[6:], bot_id=2, text="hi", signal_ts=7,
        ))

    app = Flask(__name__)
    app.secret_key = "t"
    create_admin_blueprint(
        app=app, password_hash=b"x", settings_store=SettingsStore(db),
        signal_handler=None, loop=bg_loop, admin_phone="+1",
        context_registry=registry, dispatcher=SimpleNamespace(archive=archive),
    )
    client = app.test_client()
    with client.session_transaction() as s:
        s["authenticated"] = True
        s["csrf_token"] = "tok"
    resp = client.post(
        f"/admin/contexts/{context_id}/purge", data={"csrf_token": "tok"},
    )
    assert resp.status_code == 302

    conn = sqlite3.connect(db)
    keys = [r[0] for r in conn.execute("SELECT context_key FROM archive_messages")]
    conn.close()
    assert keys == ["group:B"]


async def _seed_rolling_tables(db: str) -> None:
    """One exchange as the live bot stores it: the human line in
    group_messages and as a user turn (same Signal timestamp), the reply as
    an assistant turn and as a __bot__ group row (same text)."""
    ctx = f"group:{GROUP}"
    history = ConversationHistory(db, turns_per_user=10)
    group_log = GroupMessageLog(db)
    await group_log.append(GROUP, USER, "what is MU doing", message_ts=4242)
    user_id = await history.append(
        ctx, "user", "what is MU doing", user_hash=hash_phone(USER),
        sender_tail=USER[-4:], bot_id=2, source_message_ts=4242,
    )
    await history.append(
        ctx, "assistant", "Bleeding.", user_hash=hash_phone(USER),
        sender_tail=USER[-4:], bot_id=2, parent_turn_ref=f"h{user_id}",
    )
    await group_log.append_bot(GROUP, "Bleeding.", bot_id=2)


async def test_backfill_is_idempotent_across_snapshots(tmp_path):
    live = str(tmp_path / "watchlist.db")
    await _seed_rolling_tables(live)
    backup = str(tmp_path / "backup.db")
    shutil.copy(live, backup)  # a snapshot holding the same window

    conn = sqlite3.connect(live)
    ensure_schema(conn)
    first = backfill_from_db(conn, live)
    conn.commit()
    again = [backfill_from_db(conn, src) for src in (backup, live)]
    conn.commit()

    assert first["inserted"] == 2
    assert all(s["inserted"] == 0 for s in again)
    rows = conn.execute(
        "SELECT role, bot_id, text, signal_ts, turn_ref, group_ref, "
        "trigger_message_id, trigger_ts, trigger_text, id "
        "FROM archive_messages ORDER BY id"
    ).fetchall()
    conn.close()
    human, reply = rows
    assert human[:4] == ("user", None, "what is MU doing", 4242)
    assert human[4] and human[5]  # both rolling-table copies folded in
    assert reply[:3] == ("bot", 2, "Bleeding.")
    assert reply[4] and reply[5]
    assert reply[6] == human[9]  # linked to the message it answered
    assert reply[7:9] == (4242, "what is MU doing")


async def test_backfill_folds_into_rows_captured_live(tmp_path):
    db = str(tmp_path / "watchlist.db")
    await _seed_rolling_tables(db)
    archive = FeedbackArchive(db)
    ctx = f"group:{GROUP}"
    await archive.record_human_message(
        context_key=ctx, group_id=GROUP, sender=USER,
        text="what is MU doing", signal_ts=4242,
    )
    await archive.record_bot_message(
        context_key=ctx, group_id=GROUP, bot_id=2, text="Bleeding.",
        signal_ts=9_001, trigger_sender=USER, trigger_ts=4242,
    )

    conn = sqlite3.connect(db)
    stats = backfill_from_db(conn, db)
    conn.commit()
    count, with_refs = conn.execute(
        "SELECT COUNT(*), SUM(turn_ref IS NOT NULL) FROM archive_messages"
    ).fetchone()
    conn.close()
    assert stats["inserted"] == 0
    assert (count, with_refs) == (2, 2)

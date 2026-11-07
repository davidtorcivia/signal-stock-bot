"""
Append-only archive of chat traffic and the humans' implicit feedback on
the bots' messages, kept for preference training.

conversation_turns and group_messages are rolling windows (row caps plus
`llm_retention_days`), so anything older than a couple of days is gone.
Nothing here is pruned:

  archive_messages  every human message a handler dispatches and every
                    reply a bot sends back, each with the Signal
                    timestamp it carries
  archive_feedback  emoji reactions (adds and removals, one row per
                    event) and quote replies that target a bot message

Signal names a reaction's or a quote's target by (author, timestamp), so
a bot row's `signal_ts` is the join key; `target_message_id` is filled in
when the target is already archived at capture time. Engagement after a
bot message is the time-ordered human rows that follow it in the same
`context_key` (see `feedback_for`).

Identity follows conversation_turns: sha256 `sender_hash` plus the 4-char
`sender_tail`, never the raw sender. Context keys use the history form
(`group:<id>` / `dm:<hash>`), which is what ContextPolicy.storage_key()
returns, so the admin purge clears a chat here too.

Live writes go through the `capture_*` methods, which schedule a
background task and return at once. Every failure is logged and
swallowed: the archive must never delay or break a reply.
"""

import asyncio
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

import aiosqlite

from .database import apply_db_pragmas, db_session, hash_phone

logger = logging.getLogger(__name__)

# Column notes for archive_messages:
#   role            'user' (a human) or 'bot'
#   sender_hash/_tail  the human author of a user row; on a bot row, the
#                   human whose message it answered
#   signal_ts       Signal's message id (ms). NULL on backfilled bot rows:
#                   the rolling tables never stored the sent timestamp.
#   kind            bot rows: 'reply' (addressed), 'implicit' (the reactor
#                   chose to chime in) or 'fanout' (second bot answering a
#                   message that named several). NULL when backfilled.
#   styled          1 when the text went out as Signal-styled markdown,
#                   which is how LLM-written replies are sent
#   quote_ts/quote_bot_id  user rows: the message this one quote-replies to
#   trigger_*       bot rows: the human message being answered
#   turn_ref        `h<id>` of the matching conversation_turns row
#   group_ref       `g<id>` of the matching group_messages row (backfill)
#   parent_turn_ref copied from conversation_turns (h/g refs)
#   source          'live' or 'backfill:<file name>'
SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS archive_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dedupe_key TEXT NOT NULL UNIQUE,
        context_key TEXT NOT NULL,
        group_id TEXT,
        role TEXT NOT NULL,
        bot_id INTEGER,
        bot_phone TEXT,
        sender_hash TEXT,
        sender_tail TEXT,
        text TEXT NOT NULL,
        created_at REAL NOT NULL,
        signal_ts INTEGER,
        kind TEXT,
        styled INTEGER,
        quote_ts INTEGER,
        quote_bot_id INTEGER,
        trigger_ts INTEGER,
        trigger_text TEXT,
        trigger_message_id INTEGER,
        turn_ref TEXT,
        group_ref TEXT,
        parent_turn_ref TEXT,
        source TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_archive_msgs_ctx_time "
    "ON archive_messages(context_key, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_archive_msgs_ctx_signal "
    "ON archive_messages(context_key, signal_ts)",
    # One row per event, never updated: a reaction and its later removal
    # are two rows, so the state at any moment can be replayed.
    """
    CREATE TABLE IF NOT EXISTS archive_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dedupe_key TEXT NOT NULL UNIQUE,
        context_key TEXT NOT NULL,
        group_id TEXT,
        kind TEXT NOT NULL,
        target_ts INTEGER NOT NULL,
        target_bot_id INTEGER,
        target_message_id INTEGER,
        actor_hash TEXT,
        actor_tail TEXT,
        emoji TEXT,
        is_remove INTEGER NOT NULL DEFAULT 0,
        event_ts INTEGER,
        reply_message_id INTEGER,
        text TEXT,
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_archive_fb_target "
    "ON archive_feedback(context_key, target_ts)",
    "CREATE INDEX IF NOT EXISTS idx_archive_fb_message "
    "ON archive_feedback(target_message_id)",
)

MESSAGE_COLUMNS = (
    "dedupe_key", "context_key", "group_id", "role", "bot_id", "bot_phone",
    "sender_hash", "sender_tail", "text", "created_at", "signal_ts", "kind",
    "styled", "quote_ts", "quote_bot_id", "trigger_ts", "trigger_text",
    "trigger_message_id", "turn_ref", "group_ref", "parent_turn_ref",
    "source",
)
FEEDBACK_COLUMNS = (
    "dedupe_key", "context_key", "group_id", "kind", "target_ts",
    "target_bot_id", "target_message_id", "actor_hash", "actor_tail",
    "emoji", "is_remove", "event_ts", "reply_message_id", "text",
    "created_at",
)
_INSERT_MESSAGE = (
    f"INSERT OR IGNORE INTO archive_messages ({', '.join(MESSAGE_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in MESSAGE_COLUMNS)})"
)
_INSERT_FEEDBACK = (
    f"INSERT OR IGNORE INTO archive_feedback ({', '.join(FEEDBACK_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in FEEDBACK_COLUMNS)})"
)
_FIND_BOT_MESSAGE = (
    "SELECT id, bot_id FROM archive_messages "
    "WHERE context_key = ? AND role = 'bot' AND signal_ts = ? "
    "ORDER BY id DESC LIMIT 1"
)
_FIND_USER_MESSAGE = (
    "SELECT id FROM archive_messages "
    "WHERE context_key = ? AND role = 'user' AND signal_ts = ? "
    "ORDER BY id DESC LIMIT 1"
)


def context_key_for(group_id: Optional[str], sender: Optional[str]) -> str:
    """Same key CommandContext.context_key() builds for history."""
    if group_id:
        return f"group:{group_id}"
    return f"dm:{hash_phone(sender or '')}"


def message_dedupe_key(
    context_key: str,
    author: str,
    *,
    signal_ts: Optional[int],
    created_at: float,
) -> str:
    """Identity of one archived message.

    `author` is the sender hash for a human row and `bot<id>` for a bot
    row. A Signal timestamp identifies a message exactly, so two copies
    of one envelope (webhook and websocket, or both bot accounts) and a
    backfilled row with the same `message_ts` collapse onto one key. Rows
    without one fall back to the exact `created_at`, which is the same
    float in every backup snapshot of a row.
    """
    if signal_ts:
        return f"sig:{context_key}:{author}:{int(signal_ts)}"
    return f"at:{context_key}:{author}:{created_at!r}"


def _bot_author(bot_id: Optional[int]) -> str:
    return f"bot{int(bot_id) if bot_id is not None else 0}"


def _group_id_from_key(context_key: str) -> Optional[str]:
    if context_key.startswith("group:"):
        return context_key[len("group:"):]
    return None


def _to_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


class FeedbackArchive:
    """SQLite-backed append-only store; lives in the bot's main DB.

    Nothing outside `clear_context` (the admin purge) deletes from these
    tables, and no other store's prune touches them.
    """

    def __init__(self, db_path: str = "data/watchlist.db"):
        self.db_path = Path(db_path)
        self._initialized = False
        self._init_lock: Optional[asyncio.Lock] = None
        self._write_lock: Optional[asyncio.Lock] = None
        # Strong refs: the loop only keeps weak ones, so an unreferenced
        # task can be garbage-collected before it runs.
        self._tasks: set[asyncio.Task] = set()

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self._initialized:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.db_path) as db:
                await apply_db_pragmas(db)
                for stmt in SCHEMA:
                    await db.execute(stmt)
                await db.commit()
            self._initialized = True

    # ── fire-and-forget capture ───────────────────────────────────────

    def capture_human_message(self, **fields) -> None:
        """Schedule `record_human_message`; never raises."""
        self._capture("human message", self.record_human_message, fields)

    def capture_bot_message(self, **fields) -> None:
        """Schedule `record_bot_message`; never raises."""
        self._capture("bot message", self.record_bot_message, fields)

    def capture_reaction(self, **fields) -> None:
        """Schedule `record_reaction`; never raises."""
        self._capture("reaction", self.record_reaction, fields)

    def capture_reply(
        self,
        *,
        result,
        bot,
        sender: str,
        group_id: Optional[str],
        sent_ts: Optional[int],
        bot_phone: Optional[str] = None,
        kind: str = "reply",
        trigger_ts: Optional[int] = None,
        trigger_text: Optional[str] = None,
    ) -> None:
        """Archive a CommandResult a bot just sent in answer to `sender`.
        `group_id` is where it went (None when it went by DM). Never raises."""
        try:
            text = getattr(result, "text", None)
            if not text:
                return
            self.capture_bot_message(
                context_key=context_key_for(group_id, sender),
                group_id=group_id,
                bot_id=getattr(bot, "id", None),
                bot_phone=bot_phone,
                text=text,
                signal_ts=sent_ts,
                kind=kind,
                styled=getattr(result, "styled", None),
                trigger_sender=sender,
                trigger_ts=trigger_ts,
                trigger_text=trigger_text,
                turn_ref=getattr(result, "turn_ref", None),
                parent_turn_ref=getattr(result, "parent_turn_ref", None),
            )
        except Exception as e:
            logger.warning(f"Archive: bad reply capture: {e}")

    def _capture(self, what: str, fn, fields: dict) -> None:
        try:
            coro = fn(**fields)
        except Exception as e:
            logger.warning(f"Archive: bad {what} capture: {e}")
            return
        try:
            task = asyncio.get_running_loop().create_task(
                self._guarded(what, coro)
            )
        except Exception as e:
            coro.close()
            logger.warning(f"Archive: could not schedule {what} write: {e}")
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _guarded(self, what: str, coro):
        # One write at a time, in the order they were captured (tasks start
        # in creation order and the lock is FIFO). A reply's row then always
        # finds the human message it answers, captured just before it.
        if self._write_lock is None:
            self._write_lock = asyncio.Lock()
        try:
            async with self._write_lock:
                return await coro
        except Exception as e:
            logger.warning(f"Archive: {what} write failed: {e}")
            return None

    async def drain(self) -> None:
        """Wait for every scheduled write (tests, shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # ── writes ────────────────────────────────────────────────────────

    async def _insert_message(self, db, row: dict) -> Optional[int]:
        """Insert `row` unless its dedupe key exists; return the row id."""
        values = tuple(row.get(c) for c in MESSAGE_COLUMNS)
        cursor = await db.execute(_INSERT_MESSAGE, values)
        if cursor.rowcount:
            return cursor.lastrowid
        cursor = await db.execute(
            "SELECT id FROM archive_messages WHERE dedupe_key = ?",
            (row["dedupe_key"],),
        )
        found = await cursor.fetchone()
        return found[0] if found else None

    async def _find_bot_message(self, db, context_key, signal_ts):
        cursor = await db.execute(_FIND_BOT_MESSAGE, (context_key, signal_ts))
        return await cursor.fetchone()

    async def record_human_message(
        self,
        *,
        context_key: str,
        group_id: Optional[str],
        sender: str,
        text: str,
        signal_ts: Optional[int] = None,
        quote_ts: Optional[int] = None,
        quote_bot_id: Optional[int] = None,
        created_at: Optional[float] = None,
    ) -> Optional[int]:
        """Archive one inbound human message. A quote reply to a bot
        message also lands in archive_feedback as kind='quote'."""
        if not context_key or not sender or not text:
            return None
        now = created_at if created_at is not None else time.time()
        signal_ts = _to_int(signal_ts)
        quote_ts = _to_int(quote_ts)
        sender_hash = hash_phone(sender)
        sender_tail = sender[-4:]
        row = {
            "dedupe_key": message_dedupe_key(
                context_key, sender_hash, signal_ts=signal_ts, created_at=now,
            ),
            "context_key": context_key,
            "group_id": group_id,
            "role": "user",
            "sender_hash": sender_hash,
            "sender_tail": sender_tail,
            "text": text,
            "created_at": now,
            "signal_ts": signal_ts,
            "kind": "message",
            "quote_ts": quote_ts,
            "quote_bot_id": quote_bot_id,
            "source": "live",
        }
        async with db_session(self) as db:
            message_id = await self._insert_message(db, row)
            if quote_ts:
                target = await self._find_bot_message(db, context_key, quote_ts)
                target_bot_id = target[1] if target else quote_bot_id
                # A quote of a human's message isn't feedback on a bot.
                if target is not None or quote_bot_id is not None:
                    await db.execute(_INSERT_FEEDBACK, (
                        f"q:{context_key}:{sender_hash}:"
                        f"{signal_ts if signal_ts else repr(now)}",
                        context_key, group_id, "quote", quote_ts,
                        target_bot_id, target[0] if target else None,
                        sender_hash, sender_tail, None, 0, signal_ts,
                        message_id, text, now,
                    ))
            await db.commit()
        return message_id

    async def record_bot_message(
        self,
        *,
        context_key: str,
        group_id: Optional[str],
        bot_id: Optional[int],
        text: str,
        signal_ts: Optional[int] = None,
        bot_phone: Optional[str] = None,
        kind: Optional[str] = None,
        styled: Optional[bool] = None,
        trigger_sender: Optional[str] = None,
        trigger_ts: Optional[int] = None,
        trigger_text: Optional[str] = None,
        turn_ref: Optional[str] = None,
        parent_turn_ref: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> Optional[int]:
        """Archive one message a bot sent, with the human message it answered."""
        if not context_key or not text:
            return None
        now = created_at if created_at is not None else time.time()
        signal_ts = _to_int(signal_ts)
        trigger_ts = _to_int(trigger_ts)
        row = {
            "dedupe_key": message_dedupe_key(
                context_key, _bot_author(bot_id),
                signal_ts=signal_ts, created_at=now,
            ),
            "context_key": context_key,
            "group_id": group_id,
            "role": "bot",
            "bot_id": bot_id,
            "bot_phone": bot_phone,
            "sender_hash": hash_phone(trigger_sender) if trigger_sender else None,
            "sender_tail": trigger_sender[-4:] if trigger_sender else None,
            "text": text,
            "created_at": now,
            "signal_ts": signal_ts,
            "kind": kind,
            "styled": None if styled is None else int(bool(styled)),
            "trigger_ts": trigger_ts,
            "trigger_text": trigger_text,
            "turn_ref": turn_ref,
            "parent_turn_ref": parent_turn_ref,
            "source": "live",
        }
        async with db_session(self) as db:
            if trigger_ts:
                cursor = await db.execute(
                    _FIND_USER_MESSAGE, (context_key, trigger_ts),
                )
                found = await cursor.fetchone()
                row["trigger_message_id"] = found[0] if found else None
            message_id = await self._insert_message(db, row)
            await db.commit()
        return message_id

    async def record_reaction(
        self,
        *,
        context_key: str,
        group_id: Optional[str],
        reactor: str,
        emoji: str,
        target_ts: Optional[int],
        target_bot_id: Optional[int] = None,
        is_remove: bool = False,
        event_ts: Optional[int] = None,
        created_at: Optional[float] = None,
    ) -> Optional[int]:
        """Archive one human emoji reaction (or its removal) on a bot message.

        Kept when the target is an archived bot message or its author is
        known to be one of the bots; reactions on human messages are
        dropped. `target_message_id` stays NULL when the bot message
        predates the archive; (context_key, target_ts) still identifies it.
        """
        target_ts = _to_int(target_ts)
        if not context_key or not reactor or not emoji or not target_ts:
            return None
        now = created_at if created_at is not None else time.time()
        event_ts = _to_int(event_ts)
        actor_hash = hash_phone(reactor)
        async with db_session(self) as db:
            target = await self._find_bot_message(db, context_key, target_ts)
            if target is None and target_bot_id is None:
                return None
            cursor = await db.execute(_INSERT_FEEDBACK, (
                f"rx:{context_key}:{actor_hash}:{target_ts}:{emoji}:"
                f"{int(bool(is_remove))}:{event_ts if event_ts else repr(now)}",
                context_key, group_id, "reaction", target_ts,
                target[1] if target else target_bot_id,
                target[0] if target else None,
                actor_hash, reactor[-4:], emoji, int(bool(is_remove)),
                event_ts, None, None, now,
            ))
            await db.commit()
            return cursor.lastrowid if cursor.rowcount else None

    async def clear_context(self, context_key: str) -> int:
        """Delete a chat's archive rows (admin purge). Returns messages removed."""
        if not context_key:
            return 0
        async with db_session(self) as db:
            await db.execute(
                "DELETE FROM archive_feedback WHERE context_key = ?",
                (context_key,),
            )
            cursor = await db.execute(
                "DELETE FROM archive_messages WHERE context_key = ?",
                (context_key,),
            )
            await db.commit()
            return cursor.rowcount or 0

    # ── reads ─────────────────────────────────────────────────────────

    async def feedback_for(
        self, message_id: int, *, followups: int = 5,
    ) -> Optional[dict]:
        """One bot message with everything the humans did about it:
        reactions and quotes (linked by id, or by Signal timestamp for
        rows captured before the target was archived) and the next
        `followups` human messages in the same chat."""
        async with db_session(self) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM archive_messages WHERE id = ?", (message_id,),
            )
            msg = await cursor.fetchone()
            if msg is None:
                return None
            msg = dict(msg)
            link = "target_message_id = ?"
            params: list = [message_id]
            if msg["signal_ts"]:
                link = (
                    "(target_message_id = ? OR (target_message_id IS NULL "
                    "AND context_key = ? AND target_ts = ?))"
                )
                params += [msg["context_key"], msg["signal_ts"]]
            cursor = await db.execute(
                f"SELECT * FROM archive_feedback WHERE {link} "
                "ORDER BY created_at, id",
                params,
            )
            feedback = [dict(r) for r in await cursor.fetchall()]
            cursor = await db.execute(
                "SELECT * FROM archive_messages "
                "WHERE context_key = ? AND role = 'user' "
                "AND (created_at > ? OR (created_at = ? AND id > ?)) "
                "ORDER BY created_at, id LIMIT ?",
                (msg["context_key"], msg["created_at"], msg["created_at"],
                 message_id, followups),
            )
            after = [dict(r) for r in await cursor.fetchall()]
        return {
            "message": msg,
            "reactions": [f for f in feedback if f["kind"] == "reaction"],
            "quotes": [f for f in feedback if f["kind"] == "quote"],
            "followups": after,
        }


# ── backfill from watchlist.db snapshots ──────────────────────────────

# Same reply, two rolling tables: ask_command writes the assistant turn
# and then the group_log row, and the user turn only after the answer
# comes back (thinking models take minutes). These windows bound how far
# apart the copies of one message can be stamped.
BOT_NEAR_DUP_SECONDS = 60.0
USER_NEAR_DUP_SECONDS = 600.0
_MERGE_COLUMNS = (
    "signal_ts", "bot_id", "sender_hash", "sender_tail", "trigger_ts",
    "trigger_text", "turn_ref", "group_ref", "parent_turn_ref",
)


def ensure_schema(conn: sqlite3.Connection) -> None:
    for stmt in SCHEMA:
        conn.execute(stmt)


def _merge_missing(conn, message_id: int, row: dict) -> None:
    sets = ", ".join(f"{c} = COALESCE({c}, ?)" for c in _MERGE_COLUMNS)
    conn.execute(
        f"UPDATE archive_messages SET {sets} WHERE id = ?",
        tuple(row.get(c) for c in _MERGE_COLUMNS) + (message_id,),
    )


def _import_row(conn, row: dict) -> str:
    """Insert one backfilled row, or fold it into the archived copy of
    the same message. Returns 'inserted', 'duplicate' or 'merged'."""
    found = conn.execute(
        "SELECT id FROM archive_messages WHERE dedupe_key = ?",
        (row["dedupe_key"],),
    ).fetchone()
    if found:
        _merge_missing(conn, found[0], row)
        return "duplicate"
    if row["role"] == "bot":
        window = BOT_NEAR_DUP_SECONDS
        who = "(bot_id IS ? OR bot_id IS NULL OR ? IS NULL)"
        who_args = (row.get("bot_id"), row.get("bot_id"))
    else:
        window = USER_NEAR_DUP_SECONDS
        who = "sender_hash IS ?"
        who_args = (row.get("sender_hash"),)
    near = conn.execute(
        f"""SELECT id FROM archive_messages
            WHERE context_key = ? AND role = ? AND text = ? AND {who}
              AND ABS(created_at - ?) <= ?
              AND (signal_ts IS NULL OR ? IS NULL OR signal_ts = ?)
            ORDER BY ABS(created_at - ?) LIMIT 1""",
        (row["context_key"], row["role"], row["text"], *who_args,
         row["created_at"], window, row.get("signal_ts"),
         row.get("signal_ts"), row["created_at"]),
    ).fetchone()
    if near:
        _merge_missing(conn, near[0], row)
        return "merged"
    conn.execute(_INSERT_MESSAGE, tuple(row.get(c) for c in MESSAGE_COLUMNS))
    return "inserted"


def _columns(conn, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def backfill_from_db(
    conn: sqlite3.Connection, source_path: str, *, label: Optional[str] = None,
) -> dict:
    """Import one watchlist.db snapshot's conversation_turns and
    group_messages into the archive tables on `conn`. Idempotent: rows
    already archived (from this or any other snapshot, or captured live)
    are skipped or have their missing fields filled in. The source is
    opened read-only. The caller commits."""
    label = label or Path(source_path).name
    source = f"backfill:{label}"
    stats = {"inserted": 0, "duplicate": 0, "merged": 0}
    src = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    try:
        tables = {
            r[0] for r in src.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        rows: list[dict] = []
        if "group_messages" in tables:
            cols = _columns(src, "group_messages")
            bot_col = "bot_id" if "bot_id" in cols else "NULL"
            ts_col = "message_ts" if "message_ts" in cols else "NULL"
            for r in src.execute(
                f"SELECT id, group_id, sender, text, created_at, "
                f"{bot_col} AS bot_id, {ts_col} AS message_ts "
                f"FROM group_messages ORDER BY created_at, id"
            ):
                ctx = f"group:{r['group_id']}"
                base = {
                    "context_key": ctx, "group_id": r["group_id"],
                    "text": r["text"], "created_at": r["created_at"],
                    "group_ref": f"g{r['id']}", "source": source,
                }
                if r["sender"] == "__bot__":
                    rows.append({
                        **base, "role": "bot", "bot_id": r["bot_id"],
                        "dedupe_key": message_dedupe_key(
                            ctx, _bot_author(r["bot_id"]),
                            signal_ts=None, created_at=r["created_at"],
                        ),
                    })
                else:
                    sender_hash = hash_phone(r["sender"])
                    signal_ts = _to_int(r["message_ts"])
                    rows.append({
                        **base, "role": "user", "kind": "message",
                        "sender_hash": sender_hash,
                        "sender_tail": r["sender"][-4:],
                        "signal_ts": signal_ts,
                        "dedupe_key": message_dedupe_key(
                            ctx, sender_hash, signal_ts=signal_ts,
                            created_at=r["created_at"],
                        ),
                    })
        if "conversation_turns" in tables:
            cols = _columns(src, "conversation_turns")

            def col(name: str) -> str:
                return name if name in cols else f"NULL AS {name}"

            turns = [dict(r) for r in src.execute(
                f"SELECT id, user_hash, role, content, created_at, "
                f"{col('context_key')}, {col('sender_tail')}, "
                f"{col('bot_id')}, {col('source_message_ts')}, "
                f"{col('parent_turn_ref')} "
                f"FROM conversation_turns ORDER BY id"
            )]
            by_ref = {f"h{t['id']}": t for t in turns}
            for t in turns:
                ctx = t["context_key"] or (
                    f"dm:{t['user_hash']}" if t["user_hash"] else None
                )
                if not ctx or not t["content"]:
                    continue
                base = {
                    "context_key": ctx, "group_id": _group_id_from_key(ctx),
                    "text": t["content"], "created_at": t["created_at"],
                    "sender_hash": t["user_hash"],
                    "sender_tail": t["sender_tail"],
                    "turn_ref": f"h{t['id']}",
                    "parent_turn_ref": t["parent_turn_ref"],
                    "source": source,
                }
                if t["role"] == "assistant":
                    parent = by_ref.get(t["parent_turn_ref"] or "")
                    rows.append({
                        **base, "role": "bot", "bot_id": t["bot_id"],
                        "trigger_ts": _to_int(parent["source_message_ts"]) if parent else None,
                        "trigger_text": parent["content"] if parent else None,
                        "dedupe_key": message_dedupe_key(
                            ctx, _bot_author(t["bot_id"]),
                            signal_ts=None, created_at=t["created_at"],
                        ),
                    })
                elif t["role"] == "user" and t["user_hash"]:
                    signal_ts = _to_int(t["source_message_ts"])
                    rows.append({
                        **base, "role": "user", "kind": "message",
                        "signal_ts": signal_ts,
                        "dedupe_key": message_dedupe_key(
                            ctx, t["user_hash"], signal_ts=signal_ts,
                            created_at=t["created_at"],
                        ),
                    })
    finally:
        src.close()

    for row in rows:
        stats[_import_row(conn, row)] += 1
    link_triggers(conn)
    return stats


def link_triggers(conn: sqlite3.Connection) -> None:
    """Point bot rows at the archived human message they answered, by
    Signal timestamp or by the conversation_turns parent ref."""
    conn.execute(
        """UPDATE archive_messages SET trigger_message_id = (
               SELECT u.id FROM archive_messages u
               WHERE u.context_key = archive_messages.context_key
                 AND u.role = 'user'
                 AND (u.signal_ts = archive_messages.trigger_ts
                      OR u.turn_ref = archive_messages.parent_turn_ref
                      OR u.group_ref = archive_messages.parent_turn_ref)
               ORDER BY u.id LIMIT 1)
           WHERE role = 'bot' AND trigger_message_id IS NULL
             AND (trigger_ts IS NOT NULL OR parent_turn_ref IS NOT NULL)"""
    )

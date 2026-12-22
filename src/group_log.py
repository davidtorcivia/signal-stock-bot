"""
Rolling log of group chat messages — inbound user posts AND the bot's own
replies (stored under the BOT_SENDER sentinel via `append_bot`).

Used as LLM context when !ask is invoked inside a group, and by the
reactor when evaluating new messages. Sender is masked to the last 4
digits before being handed to the LLM.

Bot rows can be filtered by the context's purge floor on read so that a
purged context never re-anchors on its pre-purge voice. Inbound user
rows are NOT gated — wiping the room's chatter would defeat situational
awareness for unrelated reasons.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import aiosqlite

from .database import db_session

logger = logging.getLogger(__name__)

# Hard cap per group — protects the DB from runaway chat volume.
# The admin-configurable setting (group_context_messages) controls how many
# of these are actually fed to the LLM.
MAX_ROWS_PER_GROUP = 500

# Default retention when no setting is provided. Used as a safety floor.
DEFAULT_RETENTION_DAYS = 7

# Sentinel `sender` value for the bot's own replies. Stored in the same
# `sender` column as user phones so group_context renders chronologically;
# label resolution layers (NameRegistry.label_for, the per-command
# `_sender_label` helpers) translate this back to the configured bot name.
# Chosen to be unambiguously not a phone number.
BOT_SENDER = "__bot__"


class GroupMessageLog:
    """SQLite-backed rolling log of group chat messages.

    Two layers of pruning run on every append:
      1. Row cap per group (hard ceiling — `MAX_ROWS_PER_GROUP`).
      2. Age cap across the whole table (soft — `llm_retention_days` from
         the settings store, defaulting to 7).
    """

    def __init__(
        self,
        db_path: str = "data/watchlist.db",
        settings_store=None,
        enricher=None,
    ):
        self.db_path = Path(db_path)
        self.settings_store = settings_store
        # Optional async callable: text -> expanded text. Used to inline tweet
        # content (and any other URL types added later) so LLM context contains
        # the substance of shared links, not just the URLs.
        self.enricher = enricher
        self._initialized = False

    def _retention_seconds(self) -> float:
        if self.settings_store is None:
            return DEFAULT_RETENTION_DAYS * 86400.0
        return self.settings_store.get_int(
            "llm_retention_days", DEFAULT_RETENTION_DAYS, min_value=1,
        ) * 86400.0

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            from .database import apply_db_pragmas
            await apply_db_pragmas(db)
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS group_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    bot_id INTEGER,
                    message_ts INTEGER,
                    in_history INTEGER
                )
                """
            )
            # Migration: add bot_id column for existing installs. NULL on
            # legacy bot rows is fine — the renderer falls back to the
            # default-bot display name when bot_id is missing, so the
            # pre-multi-bot single-bot experience is preserved.
            cursor = await db.execute("PRAGMA table_info(group_messages)")
            cols = {r[1] for r in await cursor.fetchall()}
            if "bot_id" not in cols:
                await db.execute(
                    "ALTER TABLE group_messages ADD COLUMN bot_id INTEGER"
                )
            if "message_ts" not in cols:
                # dataMessage.timestamp is Signal's stable source-message id.
                # It lets conversation history and group context identify the
                # same human turn exactly instead of comparing mutable text.
                await db.execute(
                    "ALTER TABLE group_messages ADD COLUMN message_ts INTEGER"
                )
            if "in_history" not in cols:
                # 0 marks a bot post that conversation history doesn't hold
                # (command output, scheduled posts). NULL on every other row.
                await db.execute(
                    "ALTER TABLE group_messages ADD COLUMN in_history INTEGER"
                )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_group_msgs_time "
                "ON group_messages(group_id, created_at)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_group_msgs_signal_id "
                "ON group_messages(group_id, message_ts)"
            )
            await db.commit()
        self._initialized = True

    async def append(
        self,
        group_id: str,
        sender: str,
        text: str,
        *,
        message_ts: Optional[int] = None,
    ) -> None:
        """Record a message and prune by both row-cap and age."""
        if not group_id or not text:
            return

        # Inline-expand any embedded link content (tweets, etc.) so LLM context
        # later sees the substance of shared links rather than opaque URLs.
        if self.enricher is not None:
            try:
                text = await self.enricher.expand(text)
            except Exception as e:
                logger.debug(f"Enrichment failed (storing raw): {e}")

        await self._ensure_initialized()
        now = time.time()
        age_cutoff = now - self._retention_seconds()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO group_messages "
                "(group_id, sender, text, created_at, message_ts) "
                "VALUES (?, ?, ?, ?, ?)",
                (group_id, sender, text, now, message_ts),
            )
            # Age-based purge (applies to the whole table)
            await db.execute(
                "DELETE FROM group_messages WHERE created_at < ?",
                (age_cutoff,),
            )
            # Row-cap purge for this group
            await db.execute(
                """DELETE FROM group_messages
                   WHERE group_id = ?
                     AND id NOT IN (
                         SELECT id FROM group_messages
                         WHERE group_id = ?
                         ORDER BY created_at DESC, id DESC
                         LIMIT ?
                     )""",
                (group_id, group_id, MAX_ROWS_PER_GROUP),
            )
            await db.commit()

    async def clear_bot_rows(self, group_id: str) -> int:
        """Delete every BOT_SENDER row in `group_id`. Returns rowcount.

        Called by the admin purge action; the purge floor on the context
        is the long-term guarantee, but deleting the rows up front keeps
        the DB clean and means readers don't have to filter the bulk of
        what's there. User-authored rows are untouched.
        """
        if not group_id:
            return 0
        await self._ensure_initialized()
        async with db_session(self) as db:
            cursor = await db.execute(
                "DELETE FROM group_messages "
                "WHERE group_id = ? AND sender = ?",
                (group_id, BOT_SENDER),
            )
            await db.commit()
            return cursor.rowcount or 0

    async def find_recent_sender_by_tail(
        self, group_id: str, tail: str, *, limit: int = 200
    ) -> Optional[str]:
        """Find the most recent phone number in `group_id` whose last
        4 chars match `tail`. Returns None when no match found.

        Used by `predict_for` to attribute a prediction to an
        unregistered user the LLM only knows by their `...4810` tail
        from the group_context block. We scan inbound messages (the
        bot's own posts have BOT_SENDER as their sender, so they're
        naturally excluded).
        """
        tail = (tail or "").strip()
        if not tail or not group_id:
            return None
        async with db_session(self) as db:
            cursor = await db.execute(
                """SELECT sender FROM group_messages
                   WHERE group_id = ?
                     AND sender != ?
                     AND substr(sender, -4) = ?
                   ORDER BY created_at DESC
                   LIMIT 1""",
                (group_id, BOT_SENDER, tail),
            )
            row = await cursor.fetchone()
        return row[0] if row else None

    async def append_bot(
        self,
        group_id: str,
        text: str,
        *,
        bot_id: Optional[int] = None,
        in_history: bool = True,
    ) -> None:
        """Record one of the bot's own replies under the BOT_SENDER sentinel.

        `in_history=False` marks a post that didn't come from !ask, so the
        bot's own prompt has to show it: nothing else will.

        `bot_id` (when provided) records WHICH bot in a multi-bot group
        wrote the row — used by the renderer to attribute history with
        the writer's display name rather than the active bot's. Legacy
        callers that don't know the bot id pass None; the renderer
        falls back to the active bot for those.

        Same row-cap and age purges as `append`, but skips the enricher —
        bot answers come out of the writer LLM already enriched, and any
        URLs they contain were the model's choice; re-expanding could
        bloat or distort the message that actually went to the chat.
        """
        if not group_id or not text:
            return
        await self._ensure_initialized()
        now = time.time()
        age_cutoff = now - self._retention_seconds()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO group_messages "
                "(group_id, sender, text, created_at, bot_id, in_history) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (group_id, BOT_SENDER, text, now, bot_id, None if in_history else 0),
            )
            await db.execute(
                "DELETE FROM group_messages WHERE created_at < ?",
                (age_cutoff,),
            )
            await db.execute(
                """DELETE FROM group_messages
                   WHERE group_id = ?
                     AND id NOT IN (
                         SELECT id FROM group_messages
                         WHERE group_id = ?
                         ORDER BY created_at DESC, id DESC
                         LIMIT ?
                     )""",
                (group_id, group_id, MAX_ROWS_PER_GROUP),
            )
            await db.commit()

    async def recent(
        self,
        group_id: str,
        limit: int,
        exclude_last: int = 0,
        floor_at: Optional[float] = None,
    ) -> list[dict]:
        """
        Return up to `limit` recent messages for a group in chronological order.

        `exclude_last` skips the N newest rows — used by !ask so the current
        command itself isn't echoed into its own context.

        `floor_at` is the context's purge floor: EVERY row older than the
        floor — bot AND user — is filtered out client-side after the fetch.
        A purge means "the room starts fresh", so the pre-purge human
        chatter must vanish from <group_context> too; leaving it in let the
        bots reconstruct (and keep reacting to) the very conversation the
        purge was meant to erase. Bot rows are also physically deleted by
        the purge action; this read-side floor is the belt-and-braces that
        holds even for surviving rows (and for user rows, which are kept on
        disk as the room's record but hidden from the model).
        """
        if limit <= 0 or not group_id:
            return []
        async with db_session(self) as db:
            cursor = await db.execute(
                """SELECT id, sender, text, created_at, bot_id, message_ts,
                          in_history
                   FROM group_messages
                   WHERE group_id = ?
                   ORDER BY created_at DESC, id DESC
                   LIMIT ? OFFSET ?""",
                (group_id, limit, exclude_last),
            )
            rows = await cursor.fetchall()
        # bot_id is None for user rows AND for legacy bot rows from
        # before the column existed — both are valid; the renderer
        # decides display.
        result = [
            {
                "id": r[0],
                "sender": r[1],
                "text": r[2],
                "created_at": r[3],
                "bot_id": r[4],
                "message_ts": r[5],
                "in_history": r[6] != 0,
            }
            for r in reversed(rows)
        ]
        if floor_at is not None:
            result = [
                m for m in result if (m["created_at"] or 0) >= floor_at
            ]
        return result


async def recent_around(
    log,
    group_id: str,
    limit: int,
    message_ts: Optional[int],
    floor_at: Optional[float] = None,
) -> list[dict]:
    """Up to `limit` recent rows, leaving out the message being handled.

    That message is not always the newest row: people keep typing while the
    bot works. Rows posted after it carry `newer=True`. Without a timestamp
    the newest row is assumed to be the message.
    """
    if message_ts is None:
        return await log.recent(
            group_id, limit=limit, exclude_last=1, floor_at=floor_at,
        )
    rows = await log.recent(group_id, limit=limit + 1, floor_at=floor_at)
    out: list[dict] = []
    seen = False
    for row in rows:
        if row.get("message_ts") == message_ts:
            seen = True
        else:
            out.append({**row, "newer": seen})
    return out[-limit:]

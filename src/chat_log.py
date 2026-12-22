"""The `chat_log` tool: let the model look back through the group's own chat.

A prompt only carries what was said since the bot last answered. Everything
older is still in GroupMessageLog; this reads it on request.
"""

import time
from typing import Optional

from .group_log import BOT_SENDER, MAX_ROWS_PER_GROUP
from .llm.history import _retrieval_tokens, format_history_timestamp

CHAT_LOG_TOOL_NAME = "chat_log"
_MAX_LINES = 40
_MAX_LINE_CHARS = 500
_MAX_TOTAL_CHARS = 9_000  # leaves room for JSON escaping in the tool envelope

CHAT_LOG_TOOL = {
    "type": "function",
    "function": {
        "name": CHAT_LOG_TOOL_NAME,
        "description": (
            "Read back this group's recent messages, including ones that "
            "scrolled out of your context. Use for 'what did I miss', 'what "
            "did Dave say about X', or settling who said what. Returns the "
            "newest matches, oldest first. All arguments are optional; with "
            "none you get the latest messages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Words to look for, e.g. 'NVDA earnings'.",
                },
                "speaker": {
                    "type": "string",
                    "description": (
                        "Only this person, named as in the chat labels. "
                        "'you' for your own messages."
                    ),
                },
                "hours": {
                    "type": "number",
                    "description": "Only the last N hours.",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Most messages to return, up to {_MAX_LINES}.",
                },
                "skip": {
                    "type": "integer",
                    "description": (
                        "Pass over this many of the newest matches, to read "
                        "further back."
                    ),
                },
            },
        },
    },
}


class ChatLog:
    def __init__(self, group_log, settings_store, name_registry=None, bot_registry=None):
        self.group_log = group_log
        self.store = settings_store
        self.names = name_registry
        self.bots = bot_registry

    def allows(self, policy) -> bool:
        """Groups only, and only while messages are being recorded."""
        return (
            policy is not None
            and (policy.kind == "group" or policy.key == "default:group")
            and self.store.get_int("group_context_messages", 0, min_value=0) > 0
        )

    def _speaker(self, row: dict, bot_id: Optional[int]) -> str:
        if row["sender"] != BOT_SENDER:
            if self.names is None:
                return f"...{str(row['sender'])[-4:]}"
            return self.names.label_for(row["sender"])
        if row["bot_id"] is None or row["bot_id"] == bot_id:
            return "you"
        bot = self.bots.get_sync(row["bot_id"]) if self.bots is not None else None
        return f"Bot: {bot.display_name}" if bot is not None else "Bot"

    async def read(self, args: dict, ctx) -> str:
        hours = _number(args.get("hours"))
        limit = _number(args.get("limit"))
        limit = max(1, min(_MAX_LINES, int(limit))) if limit else _MAX_LINES
        skip = int(_number(args.get("skip")) or 0)
        rows = await self.group_log.recent(
            ctx.group_id, MAX_ROWS_PER_GROUP,
            floor_at=getattr(ctx.policy, "purge_floor_at", None),
        )
        bot_id = ctx.bot_id
        rows = [
            {**row, "speaker": self._speaker(row, bot_id)} for row in rows
            if ctx.message_timestamp is None
            or row["message_ts"] != ctx.message_timestamp
        ]
        if not rows:
            return "Nothing is recorded for this chat yet."
        since = format_history_timestamp(rows[0]["created_at"])

        if hours:
            newest = rows[-1]["created_at"]
            rows = [r for r in rows if r["created_at"] >= time.time() - hours * 3600]
            if not rows:
                return (
                    f"No messages in the last {hours:g} hours; the newest is "
                    f"from {format_history_timestamp(newest)}."
                )
        wanted = str(args.get("speaker") or "").strip().lstrip("@").casefold()
        if wanted:
            own = getattr(ctx.bot, "display_name", None) or ""
            if wanted in {"yourself", "me", own.casefold()}:
                wanted = "you"
            people = {r["speaker"] for r in rows}
            named = {p for p in people if p.casefold() == wanted} or {
                p for p in people if wanted in p.casefold()
            }
            if not named:
                return (
                    f"No messages from {args['speaker']!r}. People in this "
                    f"stretch of the log: {', '.join(sorted(people))}."
                )
            rows = [r for r in rows if r["speaker"] in named]
        query = str(args.get("query") or "").strip()
        if query:
            rows = _matching(rows, query)
            if not rows:
                return (
                    f"No messages match {query!r}. The log goes back to {since}; "
                    "try other words, or no query."
                )

        matched = len(rows)
        rows = rows[:max(0, matched - skip)]
        if not rows:
            return f"Only {matched} messages match; skip={skip} passes them all."

        lines: list[str] = []
        size = 0
        for row in reversed(rows[-limit:]):
            text = " ".join(str(row["text"]).split())
            if len(text) > _MAX_LINE_CHARS:
                text = text[:_MAX_LINE_CHARS] + "…"
            line = f"[{row['speaker']}, {format_history_timestamp(row['created_at'])}] {text}"
            size += len(line) + 1
            if lines and size > _MAX_TOTAL_CHARS:
                break
            lines.append(line)
        header = f"{len(lines)} of {matched} messages. The log goes back to {since}."
        if len(lines) < len(rows):
            header += (
                f" Call again with skip={skip + len(lines)} for the "
                f"{len(rows) - len(lines)} before these."
            )
        return "\n".join([header, *reversed(lines)])


def _number(value) -> Optional[float]:
    """A positive number, or None for anything else a model might send."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number < 1e6 else None


def _matching(rows: list[dict], query: str) -> list[dict]:
    """Rows with every word of the query, else rows with any of them."""
    words = _retrieval_tokens(query)
    if not words:
        return [r for r in rows if query.casefold() in r["text"].casefold()]
    found = [(r, words & _retrieval_tokens(r["text"])) for r in rows]
    return (
        [r for r, hits in found if hits == words]
        or [r for r, hits in found if hits]
    )


def chat_log_schemas(chat_log: Optional[ChatLog], policy) -> list[dict]:
    return [CHAT_LOG_TOOL] if chat_log is not None and chat_log.allows(policy) else []


async def dispatch_chat_log(chat_log: Optional[ChatLog], args, ctx) -> str:
    # The group comes from the message being answered, never from the model.
    if (
        chat_log is None or ctx is None or not ctx.group_id
        or not chat_log.allows(ctx.policy)
    ):
        return "ERROR: the chat log isn't available here."
    return await chat_log.read(args if isinstance(args, dict) else {}, ctx)

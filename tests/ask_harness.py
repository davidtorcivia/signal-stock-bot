"""The real !ask command over real stores, with a scripted model."""

import copy
import itertools
import json
import time
from types import SimpleNamespace

from src.commands.ask_command import AskCommand
from src.commands.base import CommandContext
from src.contexts.policy import ContextPolicy
from src.group_log import GroupMessageLog
from src.llm.client import LLMClient
from src.llm.history import ConversationHistory
from src.settings_store import SettingsStore
from src.users import NameRegistry


class ScriptedLLM(LLMClient):
    """Plays `replies` in order, then says "ok". A reply is text, a
    (text, [(tool, args), ...]) pair, or an exception to raise."""

    def __init__(self, store, replies=()):
        super().__init__(store)
        self.replies = list(replies)
        self.seen: list[tuple[list, list]] = []

    async def chat_messages(self, messages, tools=None, **kwargs):
        self.seen.append((copy.deepcopy(messages), copy.deepcopy(tools or [])))
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, Exception):
            raise reply
        text, calls = (reply, []) if isinstance(reply, str) else reply
        message = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [
                {"id": f"c{len(self.seen)}-{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)
            ]
        return message

    def system(self, call=-1) -> str:
        return self.seen[call][0][0]["content"]

    def prompt(self, call=-1) -> str:
        """Everything after the system message, as text."""
        return "\n".join(str(m["content"]) for m in self.seen[call][0][1:])

    def tool_names(self, call=-1) -> set[str]:
        return {t["function"]["name"] for t in self.seen[call][1]}


class Room:
    """A group chat with the bot in it."""

    GROUP = "g1"

    def __init__(self, tmp_path, replies=(), bot=None, group_context=30, **parts):
        db = str(tmp_path / "bot.db")
        self.store = SettingsStore(db)
        self.store.set("group_context_messages", group_context)
        self.llm = ScriptedLLM(self.store, replies)
        self.names = NameRegistry(db, bot_name="Sigil")
        self.history = ConversationHistory(db, name_registry=self.names)
        self.log = GroupMessageLog(db)
        self.ask = AskCommand(
            self.llm, self.history, group_log=self.log,
            name_registry=self.names, **parts,
        )
        self.bot = bot
        self.policy = ContextPolicy(id=1, kind="group", key=self.GROUP)
        self._stamps = itertools.count(int(time.time() * 1000))

    async def says(self, phone, text) -> int:
        """Someone posts to the group without addressing the bot."""
        stamp = next(self._stamps)
        await self.log.append(self.GROUP, phone, text, message_ts=stamp)
        return stamp

    def context(self, phone, question, **fields) -> CommandContext:
        fields.setdefault("message_timestamp", next(self._stamps))
        return CommandContext(
            sender=phone, group_id=self.GROUP, raw_message=f"!ask {question}",
            command="ask", args=question.split(), policy=self.policy,
            bot=self.bot, **fields,
        )

    async def asks(self, phone, question, **fields):
        stamp = await self.says(phone, question)
        return await self.ask.execute(
            self.context(phone, question, message_timestamp=stamp, **fields)
        )

    async def turns(self) -> list[tuple[str, str]]:
        return [
            (t["role"], t["_raw_content"]) for t in await self.history.load(
                f"group:{self.GROUP}", include_internal=True,
            )
        ]


def ready_client(**attrs):
    """Stands in for a configured deep-think or tool-bot client."""
    return SimpleNamespace(status=lambda: {"ready": True}, **attrs)

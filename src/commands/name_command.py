"""
!name: people choose what the bot calls them.
"""

import re
import unicodedata

from ..database import hash_phone
from ..memory import SUBJECT_FREETEXT_PREFIX, SubjectResolver
from .base import BaseCommand, CommandContext, CommandResult

MAX_NAME_CHARS = 24


def name_hint(ctx: CommandContext, label: str) -> str:
    """A line telling someone still shown as "...4137" how to fix that."""
    if not label.startswith("..."):
        return ""
    if ctx.policy is not None and not ctx.policy.allows_command(NameCommand.name):
        return ""
    return f"\n  You're {label} here. Set your name with `!name Dave`."


class NameCommand(BaseCommand):
    name = "name"
    aliases = ["callme"]
    description = "Choose what the bot calls you."
    tool_description = (
        "Set what the person asking is called. Call this (not `remember`) "
        "when they say \"call me X\" or \"my name is X\" about themselves. "
        "It can't name anyone else."
    )
    usage = "!name Dave"
    help_explanation = (
        "Your name shows on predictions, tips and the leaderboard, and it's "
        "how I'll know you in every chat we share. `!name` alone shows the "
        "one I have."
    )

    def __init__(self, name_registry, bot_registry=None):
        self.names = name_registry
        self.bots = bot_registry

    def _bot_names(self) -> set[str]:
        out = {self.names.bot_name}
        for bot in self.bots.list_sync() if self.bots is not None else []:
            out |= bot.alias_set() | {bot.slug}
        return out

    async def execute(self, ctx: CommandContext) -> CommandResult:
        user_hash = hash_phone(ctx.sender)
        current = self.names.display_name_sync(user_hash=user_hash, tail="")

        raw = " ".join(ctx.args)
        name = unicodedata.normalize("NFKC", raw).strip(" @\"'“”‘’")
        if not raw.strip():
            if current == "...?":
                return CommandResult.ok(
                    "I don't have a name for you yet. Set one with `!name Dave`."
                )
            return CommandResult.ok(
                f"You're {current}. Change it with `!name <new name>`."
            )

        # Names go into prompts as "[turn g1; Dave, 5m ago] ...", where another
        # bot is "Bot: Artaud", and into lists beside "...4137", so they can't
        # look like any of those.
        if (
            not name
            or name.startswith(".")
            or len(name) > MAX_NAME_CHARS
            or not name.isprintable()
            or re.search(r"[\[\]<>`*_~|:;]", name)
            or not re.search(r"[^\W\d]|[^\x00-\x7f]", name)
        ):
            return CommandResult.error(
                f"That won't work as a name. Use up to {MAX_NAME_CHARS} "
                f"characters, with some letters and no brackets, colons or formatting."
            )

        # Everyone sharing a name is one person to the bot, memories and all,
        # so nobody can take a name that already means someone or something.
        mine = self.names.same_person(user_hash)
        key, _ = SubjectResolver(self.names).resolve(name, bot_names=self._bot_names())
        reserved = f"{SUBJECT_FREETEXT_PREFIX}self"
        # An emoji or non-Latin name nobody has yet resolves to "".
        unclaimed = not key or key.startswith(SUBJECT_FREETEXT_PREFIX)
        if key == reserved or not (unclaimed or key in mine):
            return CommandResult.error(
                f"{name} is already taken. Try something a little different. "
                f"(If that's you on another account, pick any other name for "
                f"now, and an admin can give both the same one on the Users page.)"
            )

        try:
            for h in mine:
                await self.names.set_name(name, user_hash=h)
        except Exception:
            return CommandResult.error("Couldn't save that name. Try again in a minute.")
        return CommandResult.ok(f"Done, you're {name} everywhere now.")

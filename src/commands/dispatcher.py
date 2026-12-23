"""
Command dispatcher - routes messages to appropriate handlers.

Supports:
- Standard command prefix (e.g., !price AAPL)
- Inline symbol mentions (e.g., $AAPL in natural text)
- Context awareness (pronouns)
- Multi-intent parsing ("Chart Apple and show RSI")
"""

import logging
import re
import time
from typing import Any, Optional
from collections import defaultdict, deque
from functools import partial
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .base import BaseCommand, CommandContext, CommandResult
from ..cache import get_metrics
from ..admin.events import get_bus
from ..llm.transcript import ActiveContext, set_active as set_active_transcript

logger = logging.getLogger(__name__)

# Audit logger - separate file
_audit_logger: Optional[logging.Logger] = None

def get_audit_logger() -> logging.Logger:
    """Get or create the rotating audit logger."""
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = logging.getLogger("audit")
        _audit_logger.setLevel(logging.INFO)
        _audit_logger.propagate = False  # Keep audit traffic out of bot.log
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        handler = RotatingFileHandler(
            log_dir / "audit.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=5,
        )
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        _audit_logger.addHandler(handler)
    return _audit_logger


class UserRateLimiter:
    """Per-user rate limiting with periodic eviction of inactive users."""

    def __init__(self, limit: int = 30, window: int = 60, sweep_interval: int = 300):
        self.limit = limit
        self.window = window
        self.sweep_interval = sweep_interval
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._last_sweep = time.time()

    def _sweep(self, now: float) -> None:
        """Drop users with no requests inside the window."""
        window_start = now - self.window
        stale = [u for u, ts in self._requests.items() if not ts or ts[-1] < window_start]
        for u in stale:
            del self._requests[u]
        self._last_sweep = now

    def check(self, user: str) -> tuple[bool, int]:
        """
        Returns (allowed, retry_after_seconds).
        """
        now = time.time()
        if now - self._last_sweep > self.sweep_interval:
            self._sweep(now)

        window_start = now - self.window
        self._requests[user] = [t for t in self._requests[user] if t > window_start]

        if len(self._requests[user]) >= self.limit:
            oldest = self._requests[user][0]
            retry_after = int(oldest + self.window - now) + 1
            return False, retry_after

        self._requests[user].append(now)
        return True, 0


def levenshtein_distance(s1: str, s2: str) -> int:
    """Calculate Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


# Pattern for inline symbol mentions like $AAPL, $BTC-USD. Whole words only, so
# "A$AP" and "$bitcoin" aren't read as the tickers AP and BITCO.
SYMBOL_MENTION_PATTERN = re.compile(
    r'(?<![\w$])\$([A-Z]{1,5}(?:[-\.][A-Z]{1,5})?)(?!\w)', re.IGNORECASE,
)

# Pattern for "corn" easter egg (Bitcoin insider joke) - whole word only
CORN_PATTERN = re.compile(r'\bcorn\b', re.IGNORECASE)

# Commands that take everything after them, even a "!word" that would otherwise
# start the next command in a chain ("!help !chart").
FREE_TEXT_COMMANDS = frozenset({"ask", "help", "predict"})

# Commands whose first word is never a ticker, however much it looks like one.
_NOT_ABOUT_A_SYMBOL = frozenset({
    "ask", "help", "iching", "name", "numerology", "predictions", "tarot",
})

# What makes "!predict this ..." about a stock: "this closes above 300", but
# not "this winter will be the warmest ever".
_STOCK_CLAIM = re.compile(
    r"\b(above|below|over|under|clos\w+|hits?|reach\w*|trad\w+)\b|[$%<>]", re.IGNORECASE,
)


class CommandDispatcher:
    """
    Routes incoming messages to appropriate command handlers.
    
    Supports:
    - Configurable command prefix
    - Command aliases
    - Inline symbol mentions ($AAPL)
    - Unknown command handling
    - Context awareness
    """
    
    def __init__(self, prefix: str = "!", enable_inline_symbols: bool = True,
                 bot_name: str = "Stock Bot", rate_limit: int = 30, context_manager=None,
                 max_message_length: int = 4000, settings_store=None,
                 group_log=None, context_registry=None, llm_client=None,
                 ask_command=None, reactor=None, bot_registry=None):
        self.prefix = prefix
        self.enable_inline_symbols = enable_inline_symbols
        self.bot_name = bot_name
        self.context_manager = context_manager
        self.max_message_length = max_message_length
        self.settings_store = settings_store
        self.group_log = group_log
        self.context_registry = context_registry
        self.llm_client = llm_client
        self.ask_command = ask_command
        self.reactor = reactor
        self.bot_registry = bot_registry
        # Late-bound by main.py. signal_handler is the legacy
        # single-handler ref (== signal_pool.default()); signal_pool
        # exposes per-bot routing for multi-phone installs. Used by
        # dispatch_implicit_ask, which fires from the reactor outside
        # the normal request/response path and so must send its own
        # message.
        self.signal_handler: Any = None
        self.signal_pool: Any = None
        # Late-bound by main.py: the list object the admin commands share.
        self.admin_numbers: list[str] = []
        self.media_requests: Any = None  # late-bound by main.py when configured
        # FeedbackArchive, late-bound by main.py. None = no capture.
        self.archive: Any = None
        # (group, timestamp) of messages it took, so a second bot addressed
        # in the same message doesn't answer too.
        self.media_taken: deque = deque(maxlen=50)
        self.commands: dict[str, BaseCommand] = {}
        self._rate_limiter = UserRateLimiter(limit=rate_limit)
        self._corn_cooldown: dict[str, float] = {}  # sender -> last triggered timestamp
        self._pattern = re.compile(
            rf"^{re.escape(prefix)}([\w?]+)(?:\s+(.*))?$",
            re.IGNORECASE | re.DOTALL
        )

    def _resolve_bot(self, group_id: Optional[str], policy=None, addressed_bot=None):
        """Pick the bot whose voice this command will speak with.

        Order: explicit alias mention > per-context pin
        (`policy.default_bot_id`) > registry's default-for-kind > None.
        SignalHandler resolves the addressed bot from the inbound text
        and passes it down; dispatcher honors it when set and enabled.

        A pinned bot that's been disabled or deleted falls through to
        the registry default rather than blocking the chat."""
        if addressed_bot is not None and getattr(addressed_bot, "enabled", True):
            return addressed_bot
        if self.bot_registry is None:
            return None
        if policy is not None:
            pinned = getattr(policy, "default_bot_id", None)
            if pinned is not None:
                bot = self.bot_registry.get_sync(pinned)
                if bot and bot.enabled:
                    return bot
        kind = "group" if group_id else "dm"
        return self.bot_registry.default_for_kind_sync(kind)

    def _refresh_live_settings(self) -> None:
        """Pull live-editable values from the settings store."""
        if not self.settings_store:
            return
        bot_name = self.settings_store.get_stripped("bot_name")
        if bot_name:
            self.bot_name = bot_name
        self._rate_limiter.limit = self.settings_store.get_int(
            "user_rate_limit", self._rate_limiter.limit, min_value=1,
        )
        self.max_message_length = self.settings_store.get_int(
            "max_message_length", self.max_message_length, min_value=1,
        )

        # Live alias for the !ask command — keeps the base name registered too.
        ask_cmd = self.commands.get("ask")
        if ask_cmd is not None:
            alias = self.settings_store.get_stripped("ask_command_name").lower()
            if alias and alias != "ask" and self.commands.get(alias) is not ask_cmd:
                self.commands[alias] = ask_cmd
    
    def register(self, command: BaseCommand):
        """Register a command handler"""
        self.commands[command.name.lower()] = command
        for alias in command.aliases:
            self.commands[alias.lower()] = command
        logger.info(f"Registered command: {command.name} (aliases: {command.aliases})")
    
    def parse_message(self, text: str) -> Optional[tuple[str, list[str]]]:
        """
        Parse message into command and args.
        Returns None if not a command.
        """
        text = text.strip()
        match = self._pattern.match(text)
        
        if not match:
            return None
        
        command = match.group(1).lower()
        args_str = match.group(2) or ""
        
        # Split args, preserving quoted strings
        args = args_str.split() if args_str.strip() else []
        
        return command, args
    
    def _split_chain(self, message: str) -> list[str]:
        """Split "!price AAPL !news AAPL" into one string per command.

        A new command starts only where whitespace is followed by the prefix
        and a word, so the "!" in "wait! what" stays part of the text.
        """
        message = message.strip()
        starts = [0] + [
            m.end() for m in re.finditer(
                rf'\s+(?={re.escape(self.prefix)}\w)', message,
            )
        ]
        parts = []
        for start, end in zip(starts, starts[1:] + [len(message)]):
            parsed = self.parse_message(message[start:end])
            handler = self.commands.get(parsed[0]) if parsed else None
            if handler is not None and handler.name in FREE_TEXT_COMMANDS:
                parts.append(message[start:])
                break
            parts.append(message[start:end].strip())
        return parts

    def extract_inline_symbols(self, text: str) -> list[str]:
        """
        Extract $SYMBOL mentions from natural text.
        Returns list of symbols without the $ prefix.
        """
        matches = SYMBOL_MENTION_PATTERN.findall(text)
        # Deduplicate while preserving order
        seen = set()
        symbols = []
        for symbol in matches:
            upper = symbol.upper()
            if upper not in seen:
                seen.add(upper)
                symbols.append(upper)
        return symbols[:10]  # Limit to 10 symbols

    def _says_more_than_symbols(self, message: str, addressed_bot=None) -> bool:
        """True if words remain once $SYMBOLs, @mentions and the bot's own
        names are taken out."""
        rest = SYMBOL_MENTION_PATTERN.sub(" ", message)
        # "[@mention: ...]" is how a tapped mention arrives (message_text.py).
        rest = re.sub(r"\[@mention[^\]]*\]|@\S+", " ", rest)
        names = {self.bot_name}
        if addressed_bot is not None:
            names |= addressed_bot.alias_set()
        for name in names:
            rest = re.sub(rf"\b{re.escape(name)}\b", " ", rest, flags=re.IGNORECASE)
        return re.search(r"\w", rest) is not None

    async def dispatch(
        self,
        sender: str,
        message: str,
        group_id: Optional[str] = None,
        mentioned: bool = False,
        target_timestamp: Optional[int] = None,
        quote_text: Optional[str] = None,
        quote_author: Optional[str] = None,
        quote_timestamp: Optional[int] = None,
        addressed_bot=None,
        policy=None,
        inbound_images: Optional[list[dict]] = None,
        inbound_audio: Optional[list[dict]] = None,
    ) -> Optional[CommandResult]:
        """
        Dispatch a message to the appropriate command handler.
        """
        self._refresh_live_settings()

        # Stream a structured event to the live admin viewer. Cheap, lossy,
        # never blocks. Sender name resolution lives in ask/reactor; here we
        # just hand over the raw tail.
        get_bus().publish(
            "inbound",
            sender_tail=(sender or "")[-4:],
            group_id=group_id,
            mentioned=mentioned,
            quoted=bool(quote_text),
            text=message[:240],
        )

        # Cap oversized messages early — protects the regex/NLP path. Only
        # someone talking to the bot hears about it; a long paste into the
        # group is cut short and carries on as ordinary chatter.
        truncated = False
        if len(message) > self.max_message_length:
            if mentioned or group_id is None or message.lstrip().startswith(self.prefix):
                return CommandResult.error(
                    f"Message too long (max {self.max_message_length} chars)."
                )
            message = message[:self.max_message_length]
            truncated = True

        # Resolve access policy for this chat once per message. The
        # caller (signal handler) may have already resolved it for
        # mention routing — accept it as a kwarg to avoid the second
        # SQLite round trip.
        if policy is None and self.context_registry is not None:
            try:
                policy = await self.context_registry.resolve(group_id, sender)
            except Exception as e:
                logger.error(f"Context policy lookup failed: {e}")

        # Stash this context's identity in a ContextVar so the LLMClient
        # can decide whether to write transcripts. asyncio.Task copies
        # contextvars at create time, so child tasks (reactor, gather'd
        # tool calls) inherit the snapshot — that's intended: a mid-message
        # policy edit shouldn't retroactively flip logging on/off.
        # Default rows are excluded from logging at write-time regardless
        # of the flag value, since they fan out across unregistered chats.
        if policy is not None and policy.id is not None:
            bot = self._resolve_bot(group_id, policy=policy, addressed_bot=addressed_bot)
            transcript_on = (
                bool(getattr(policy, "transcript_logging_enabled", False))
                and policy.kind != "default"
            )
            set_active_transcript(ActiveContext(
                context_id=policy.id,
                context_label=policy.label or policy.key,
                transcript_logging_enabled=transcript_on,
                bot_id=getattr(bot, "id", None) if bot else None,
                sender_tail=(sender or "")[-4:],
                group_id=group_id,
                named=policy.kind != "default",
                llm=(policy.bot_llm or {}).get(getattr(bot, "id", None)),
            ))

        # Movie/TV request chat: everything that isn't a command or meant
        # for a bot belongs to the request handler (handed off below, after
        # the group log and rate limit). The reactor is skipped for these so
        # it can't overwrite the ⏳/✅ status reaction with its own pick.
        media_request = (
            self.media_requests is not None
            and bool(target_timestamp)
            and self.media_requests.handles(group_id)
            and not message.strip().startswith(self.prefix)
        )
        if media_request and mentioned:
            # Replying "get it in 4K" to the bot's "it's already on the
            # server" counts as a mention, but it's still a request.
            media_request = await self.media_requests.claims(
                message, group_id, sender, quote_text,
                bot_answers=bool(getattr(policy, "llm_intent", False)),
            )

        # Set when the reactor has to wait for an inline $SYMBOL lookup.
        react_after_quote = None

        # Fire-and-forget emoji reactor (groups only). Runs in parallel with
        # the rest of dispatch — never blocks command execution and never
        # surfaces output. The reactor itself swallows all errors.
        if (
            self.reactor is not None
            and group_id
            and target_timestamp
            and not media_request
        ):
            import asyncio
            # bot_will_reply suppresses should_respond inside the reactor
            # when the dispatcher can already tell the message produces a
            # reply on its own — mention or prefixed command. Without this,
            # the user gets two replies for one message.
            is_command = message.strip().startswith(self.prefix)
            bot_will_reply = (
                mentioned or is_command
            )
            # Multi-bot routing: hand the reactor the full enabled-bot
            # roster so the should_respond tool can pick which bot
            # answers in a chat with more than one resident bot. The
            # reactor falls back to the resolved `bot` when the list
            # is None/<=1, preserving single-bot behavior.
            candidate_bots: list = []
            if self.bot_registry is not None:
                try:
                    candidate_bots = [
                        b for b in self.bot_registry.list_sync()
                        if getattr(b, "enabled", True)
                    ]
                except Exception as e:
                    logger.debug(f"reactor candidate_bots lookup failed: {e}")
            reactor_bot = self._resolve_bot(
                group_id, policy=policy, addressed_bot=addressed_bot,
            )
            # An unaddressed voice note must land on a bot that can hear
            # it. The per-context default is resolved from chat settings,
            # not from capability, so in a mixed group it's a coin flip
            # whether the responder can actually play the clip — and a
            # bot that can't would be answering the bare descriptor.
            # Narrow both the roster and the single-bot fallback to the
            # bots with ears; if none exist the clip was never extracted
            # anyway, so nothing changes.
            if inbound_audio:
                with_ears = [
                    b for b in candidate_bots
                    if getattr(b, "audio_enabled", False)
                ]
                if with_ears:
                    candidate_bots = with_ears
                    if not getattr(reactor_bot, "audio_enabled", False):
                        logger.info(
                            "Reactor: routing voice note to "
                            f"{with_ears[0].slug} (default "
                            f"{getattr(reactor_bot, 'slug', None)} can't hear)"
                        )
                        reactor_bot = with_ears[0]
            react = partial(
                self.reactor.maybe_react,
                sender=sender,
                message=message,
                group_id=group_id,
                target_timestamp=target_timestamp,
                policy=policy,
                is_command=is_command,
                bot=reactor_bot,
                candidate_bots=candidate_bots,
                # The reactor's own model is text-only and scores the
                # `[voice note, 0:23]` descriptor, not the audio. It
                # carries the media so that IF it decides to answer,
                # the spontaneous !ask reaches the writer with the
                # bytes attached — otherwise an unaddressed voice
                # note gets replied to by a bot that never heard it.
                inbound_images=inbound_images,
                inbound_audio=inbound_audio,
            )
            if (
                not bot_will_reply
                and self.enable_inline_symbols
                and not truncated
                and self.extract_inline_symbols(message)
            ):
                # "$AAPL" gets a quote but "oh $hit" gets silence, and only
                # the lookup can tell them apart.
                react_after_quote = react
            else:
                asyncio.create_task(react(bot_will_reply=bot_will_reply))

        # Record group messages for LLM context (only if feature is enabled).
        if self.group_log is not None and group_id:
            ctx_limit = (
                self.settings_store.get_int("group_context_messages", 0, min_value=0)
                if self.settings_store else 0
            )
            if ctx_limit > 0:
                try:
                    await self.group_log.append(
                        group_id, sender, message,
                        message_ts=target_timestamp,
                    )
                except Exception as e:
                    logger.error(f"Failed to append to group log: {e}")

        # Check rate limit
        allowed, retry_after = self._rate_limiter.check(sender)
        if not allowed:
            return CommandResult.error(
                f"Slow down! Try again in {retry_after} seconds."
            )

        if media_request:
            import asyncio
            self.media_taken.append((group_id, target_timestamp))
            handler = self.signal_handler
            if self.signal_pool is not None:
                handler = self.signal_pool.for_bot(self._resolve_bot(
                    group_id, policy=policy, addressed_bot=addressed_bot,
                ))
            asyncio.create_task(self.media_requests.handle(
                handler, sender, message, group_id, target_timestamp, quote_text,
            ))
            return None
        
        # Record request metric
        get_metrics().record_request()

        # Easter egg: Check for "corn" (Bitcoin inside joke).
        # Respects context policy (gated as a virtual command "corn") and
        # has a 60s per-sender cooldown.
        if CORN_PATTERN.search(message):
            policy_ok = policy is None or policy.allows_command("corn")
            now = time.time()
            if policy_ok and now - self._corn_cooldown.get(sender, 0) > 60:
                # Bounded: entries older than the cooldown are dead weight,
                # so sweep them whenever the table grows past a sane size
                # (the dict otherwise accumulates one key per sender
                # forever).
                if len(self._corn_cooldown) > 256:
                    self._corn_cooldown = {
                        k: v for k, v in self._corn_cooldown.items()
                        if now - v <= 60
                    }
                self._corn_cooldown[sender] = now
                corn_result = await self._handle_corn_easter_egg()
                if corn_result:
                    return corn_result
        
        # Check for command chaining (multiple commands in one message)
        if message.count(self.prefix) > 1 and message.strip().startswith(self.prefix):
            commands = self._split_chain(message)

            if len(commands) > 1:
                results = []
                for cmd_str in commands:
                    parsed = self.parse_message(cmd_str)
                    if parsed:
                        command, args = parsed
                        result = await self._execute_command(
                            command, args, sender, cmd_str, group_id, policy,
                            quote_text=quote_text, quote_author=quote_author,
                            quote_timestamp=quote_timestamp,
                            message_timestamp=target_timestamp,
                            addressed_bot=addressed_bot,
                            inbound_images=inbound_images,
                            inbound_audio=inbound_audio,
                        )
                        if result:
                            results.append(result)

                if results:
                    return self._merge_results(results)

        # First try standard command parsing
        parsed = self.parse_message(message)

        if parsed:
            command, args = parsed
            return await self._execute_command(
                command, args, sender, message, group_id, policy,
                quote_text=quote_text, quote_author=quote_author,
                quote_timestamp=quote_timestamp,
                message_timestamp=target_timestamp,
                addressed_bot=addressed_bot,
                inbound_images=inbound_images,
                inbound_audio=inbound_audio,
            )

        is_dm = group_id is None

        # If this context wants LLM-as-intent, route through !ask instead of
        # the regex NLP parser. Every DM goes (it's a conversation, not a
        # stock query that has to pass _looks_like_query); groups only when
        # the bot is addressed.
        llm_chat = (
            (mentioned or is_dm)
            and policy is not None
            and getattr(policy, "llm_intent", False)
            and self.ask_command is not None
        )

        # Try inline symbol detection if enabled. A question about a $SYMBOL
        # goes to the LLM below; the symbol alone still gets the quick quote.
        # A ticker somewhere in a long paste isn't a request for either.
        if self.enable_inline_symbols and not truncated and not (
            llm_chat and self._says_more_than_symbols(message, addressed_bot)
        ):
            symbols = self.extract_inline_symbols(message)
            if symbols:
                logger.info(f"Detected inline symbols: {symbols}")
                # Route to price command
                result = await self._execute_command(
                    "price", symbols, sender, message, group_id, policy,
                    quote_text=quote_text, quote_author=quote_author,
                    quote_timestamp=quote_timestamp,
                    message_timestamp=target_timestamp,
                    addressed_bot=addressed_bot,
                    inbound_images=inbound_images,
                    inbound_audio=inbound_audio,
                )
                # Group chatter that only looks like a ticker: nobody asked
                # the bot, so a failed lookup stays silent.
                if not is_dm and not mentioned and not result.success:
                    result = None
                if react_after_quote is not None:
                    import asyncio
                    asyncio.create_task(
                        react_after_quote(bot_will_reply=result is not None)
                    )
                return result

        # Try natural language intent parsing
        # In groups: Only triggers if explicitly mentioned
        # In DMs: Can trigger passively if it looks like a query
        trigger_nlp = mentioned or (is_dm and self._looks_like_query(message))

        if llm_chat:
            # Strip a leading @mention so the LLM doesn't waste tokens on it.
            cleaned = re.sub(r'@\S+\s*', '', message, count=1) if mentioned else message
            cleaned = re.sub(
                rf'\b{re.escape(self.bot_name)}\b', '', cleaned, flags=re.IGNORECASE
            ).strip()
            if cleaned:
                logger.info(f"Routing to LLM intent (context={policy.key[:16]})")
                synthetic_ctx = CommandContext(
                    sender=sender,
                    group_id=group_id,
                    raw_message=f"{self.prefix}ask {cleaned}",
                    command="ask",
                    args=cleaned.split(),
                    policy=policy,
                    bot=self._resolve_bot(group_id, policy=policy, addressed_bot=addressed_bot),
                    quote_text=quote_text,
                    quote_author=quote_author,
                    quote_timestamp=quote_timestamp,
                    message_timestamp=target_timestamp,
                    routed_from_chat=True,
                    inbound_images=inbound_images or [],
                    inbound_audio=inbound_audio or [],
                )
                try:
                    answer = await self.ask_command.execute(synthetic_ctx)
                    if (self.media_requests is not None and answer is not None
                            and self.media_requests.handles(group_id)):
                        self.media_requests.heard(group_id, answer.text or "")
                    return answer
                except Exception as e:
                    logger.exception(f"llm_intent routing failed: {e}")
                    # Fall through to the NLP path below

        if trigger_nlp:
            from .intent_parser import parse_intent
            
            # Strip bot mentions before NLP parsing (e.g., "@Sigil chart AAPL" -> "chart AAPL")
            cleaned = message
            if mentioned:
                # Remove @mentions (Signal format) and bot name references
                cleaned = re.sub(r'@\S+\s*', '', cleaned, count=1)  # Remove first @mention
                # Also remove standalone bot name references
                cleaned = re.sub(rf'\b{re.escape(self.bot_name)}\b', '', cleaned, flags=re.IGNORECASE)
                cleaned = cleaned.strip()
            
            # Multi-intent support: Split by punctuation or "and"
            # e.g., "Chart Apple. Show me its RSI" or "Chart AAPL and RSI"
            
            # Protect common abbreviations from being split
            ABBREVIATIONS = ['U.S.', 'U.K.', 'e.g.', 'i.e.', 'Inc.', 'Corp.', 'Ltd.', 'Dr.', 'Mr.', 'Mrs.', 'vs.']
            abbrev_placeholders = {}
            for i, abbr in enumerate(ABBREVIATIONS):
                placeholder = f"__ABBR{i}__"
                if abbr in cleaned:
                    cleaned = cleaned.replace(abbr, placeholder)
                    abbrev_placeholders[placeholder] = abbr
            
            # Smart splitting on " and " - only split if it separates commands, not parameters
            # Heuristic: split on " and " only if what follows looks like a command
            # (contains a verb like 'show', 'chart', 'get', 'what', etc.)
            command_verbs = {'show', 'chart', 'get', 'what', 'give', 'tell', 'price', 'check', 'find', 'do'}
            
            # Load economy keywords for splitting logic
            from ..providers.fred import INDICATOR_MAPPING
            economy_keywords = {k.lower() for k in INDICATOR_MAPPING.keys()}
            economy_keywords.add('economy')
            economy_keywords.add('macro')
            
            def should_split_on_and(text):
                """Determine if ' and ' should split this text."""
                parts = re.split(r'\s+and\s+', text, maxsplit=1, flags=re.IGNORECASE)
                if len(parts) < 2:
                    return False
                
                after_and = parts[1].strip()
                if not after_and:
                    return False
                
                # We need original case for ticker detection
                # and lower case for keyword matching
                first_word_original = after_and.split()[0]
                first_word_lower = first_word_original.lower()
                
                # Split if what follows:
                # 1. Starts with a command verb
                # 2. Is capitalised (likely a ticker) - Check ORIGINAL case
                # 3. Is an economy keyword (e.g. "cpi", "unemployment")
                return (first_word_lower in command_verbs or 
                        any(c.isupper() for c in first_word_original) or
                        first_word_lower in economy_keywords)
            
            if should_split_on_and(cleaned):
                cleaned = re.sub(r'\s+and\s+', ' <SEP> ', cleaned, flags=re.IGNORECASE)
            
            # Split regex: Matches .?! NOT followed by a digit (to protect 1.5)
            split_pattern = r'[.?!]+(?!\d)'
            raw_segments = re.split(split_pattern, cleaned)
            
            segments = []
            for s in raw_segments:
                # Handle <SEP> from "and" normalization
                parts = s.split(' <SEP> ')
                for p in parts:
                    # Restore abbreviations
                    for placeholder, abbr in abbrev_placeholders.items():
                        p = p.replace(placeholder, abbr)
                    if p.strip():
                        segments.append(p.strip())
            
            logger.debug(f"Dispatch segments: {segments}")
            
            results = []
            # Context chaining: track symbol from previous segment for pronoun resolution
            chained_symbol = None
            
            for i, segment in enumerate(segments):
                intent = parse_intent(segment)
                
                # Apply confidence decay for later segments (less certain)
                if intent and i > 0:
                    intent.confidence *= 0.95  # 5% decay per segment
                
                if intent and intent.confidence >= 0.5:
                    # Context chaining: if intent has no symbols but uses pronouns, inject chained symbol
                    if not intent.symbols and chained_symbol:
                        # Check if intent args contain pronouns
                        if any(p in intent.args for p in ('it', 'that', 'this', 'its')):
                            intent.args = [chained_symbol if a in ('it', 'that', 'this', 'its') else a for a in intent.args]
                            intent.symbols = [chained_symbol]
                    
                    # Update chained symbol for next segment
                    if intent.symbols:
                        chained_symbol = intent.symbols[0]
                    
                    logger.info(f"Intent parsed: {intent.command} {intent.symbols} (confidence: {intent.confidence:.2f})")
                    # What's left ("3m", "--since=2023") isn't a ticker to price.
                    args = intent.args
                    if intent.command == "price" and intent.symbols:
                        args = intent.symbols
                    result = await self._execute_command(
                        intent.command, args, sender, message, group_id,
                        policy, addressed_bot=addressed_bot,
                        quote_text=quote_text, quote_author=quote_author,
                        quote_timestamp=quote_timestamp,
                        message_timestamp=target_timestamp,
                        inbound_images=inbound_images,
                        inbound_audio=inbound_audio,
                    )
                    if result:
                        results.append(result)
            
            if results:
                if len(results) == 1:
                    return results[0]
                return self._merge_results(results)
            
            # If mentioned but no intent, show intro
            if mentioned and not results:
                logger.info("Bot mentioned without command, providing help intro")
                return CommandResult.ok(
                    f"» Hey! I'm {self.bot_name}.\n\n"
                    "Try these:\n"
                    "• !price AAPL - Get stock price\n"
                    "• Chart Apple - Natural language\n"
                    "• $AAPL - Quick lookup\n"
                    "• !help - All commands"
                )
        
        return None
    
    def _merge_results(self, results: list[CommandResult]) -> CommandResult:
        """Merge multiple command results into one."""
        merged_text = "\n\n━━━━━━━━━━━━━━━━━━━━━━\n\n".join([r.text for r in results if r])
        merged_attachments = []
        for r in results:
            if r and r.attachments:
                merged_attachments.extend(r.attachments)
        
        return CommandResult(
            text=merged_text,
            success=all(r.success for r in results if r),
            attachments=merged_attachments,
            note_text="\n\n".join(
                filter(None, (r.unrecorded_text() for r in results if r))
            ),
        )

    def _looks_like_query(self, text: str) -> bool:
        """Check if text looks like a stock-related query."""
        if len(text) < 3:
            return False
            
        text_lower = text.lower()
        
        # Question starters
        question_words = ['what', 'how', 'show', 'get', 'tell', 'can', 'give', 'is', 'should', 'would', 'could', 'do', 'does', 'will']
        for word in question_words:
            if text_lower.startswith(word) or f" {word} " in text_lower:
                return True
        
        # Sentiment/advice patterns
        if any(p in text_lower for p in ['buy', 'sell', 'hold', 'invest', 'bullish', 'bearish', 'good investment', 'bad investment']):
            return True
        
        # Finance keywords
        finance_keywords = [
            'chart', 'price', 'rsi', 'macd', 'earnings', 'dividend',
            'news', 'rating', 'insider', 'short', 'correlation',
            'stock', 'share', 'market', 'crypto', 'bitcoin', 'analysis',
            'candlestick', 'candlesticks', 'bollinger', 'sma', 'ema',
        ]
        return any(kw in text_lower for kw in finance_keywords)

    async def _resolve_context(self, sender: str, args: list[str]) -> list[str]:
        """Resolve context-dependent arguments."""
        if not self.context_manager or not args:
            return args
        
        first_arg = args[0].lower()
        if first_arg in ('it', 'that', 'this', 'its'):
            import hashlib
            user_hash = hashlib.sha256(sender.encode()).hexdigest()
            ctx = await self.context_manager.get_context(user_hash)
            
            if ctx.last_symbol:
                logger.info(f"Resolved pronoun '{first_arg}' to '{ctx.last_symbol}' for {sender[-4:]}")
                args[0] = ctx.last_symbol
                
        return args

    async def _update_context(self, sender: str, command: str, args: list[str], success: bool):
        """Update context after command execution."""
        if not self.context_manager or not success:
            return
            
        symbol = None
        # "!name Dave" doesn't make DAVE the stock "it" means next.
        if args and self.commands[command].name not in _NOT_ABOUT_A_SYMBOL:
            candidate = args[0].upper()
            if candidate.isalpha() and 2 <= len(candidate) <= 6:
                symbol = candidate
        
        if symbol:
            import hashlib
            user_hash = hashlib.sha256(sender.encode()).hexdigest()
            await self.context_manager.update_context(user_hash, symbol=symbol, intent=command)
    
    async def _execute_command(
        self,
        command: str,
        args: list[str],
        sender: str,
        raw_message: str,
        group_id: Optional[str],
        policy=None,
        quote_text: Optional[str] = None,
        quote_author: Optional[str] = None,
        quote_timestamp: Optional[int] = None,
        message_timestamp: Optional[int] = None,
        addressed_bot=None,
        inbound_images: Optional[list[dict]] = None,
        inbound_audio: Optional[list[dict]] = None,
    ) -> CommandResult:
        """Execute a command with the given arguments."""
        handler = self.commands.get(command)
        if not handler:
            suggestion = self._find_closest_command(command)
            msg = f"Unknown command: {command}"
            if suggestion:
                msg += f"\n  Did you mean: {self.prefix}{suggestion}"
            msg += f"\nType {self.prefix}help for commands"
            return CommandResult.error(msg)

        # "!chart it" means the last ticker; "!name That Guy" doesn't.
        if handler.name not in _NOT_ABOUT_A_SYMBOL and (
            handler.name != "predict" or _STOCK_CLAIM.search(" ".join(args))
        ):
            args = await self._resolve_context(sender, args)

        # Gate on context policy (gate by canonical handler.name so aliases
        # follow their parent command's rule).
        if policy is not None and not policy.allows_command(handler.name):
            logger.info(
                f"Blocked !{handler.name} in context {policy.key[:16]} "
                f"(mode={policy.command_mode})"
            )
            return CommandResult.error(
                f"The !{handler.name} command isn't available here."
            )

        ctx = CommandContext(
            sender=sender,
            group_id=group_id,
            raw_message=raw_message,
            command=command,
            args=args,
            policy=policy,
            bot=self._resolve_bot(group_id, policy=policy, addressed_bot=addressed_bot),
            quote_text=quote_text,
            quote_author=quote_author,
            quote_timestamp=quote_timestamp,
            message_timestamp=message_timestamp,
            inbound_images=inbound_images or [],
            inbound_audio=inbound_audio or [],
        )

        if handler.has_help_flag(ctx):
             return handler.get_help_result()
        
        audit = get_audit_logger()
        audit.info(f"{sender[-4:]} | {command} {' '.join(args)}")
        
        try:
            logger.info(f"Executing {command} from {sender[-4:]}: args={args}")
            result = await handler.execute(ctx)
            logger.debug(f"Command {command} completed: success={result.success}")

            # Update context if successful
            await self._update_context(sender, command, args, result.success)

            # Post-process with LLM augmentation, if configured for this command
            # and allowed by the current context policy.
            if result.success:
                augmented = await self._maybe_augment(handler.name, result.text, ctx)
                if augmented:
                    result.text = f"{result.text}\n\n── LLM ──\n{augmented}"
                    # The augmented portion may include markdown from the LLM;
                    # mark the result so Signal renders it as styled text.
                    result.styled = True

            return result

        except Exception as e:
            logger.exception(f"Error executing command {command}")
            return CommandResult.error(f"Internal error: {type(e).__name__}")

    async def dispatch_implicit_ask(
        self,
        *,
        sender: str,
        message: str,
        group_id: Optional[str],
        policy=None,
        reason: str = "",
        bot_override=None,
        target_timestamp: Optional[int] = None,
        inbound_images: Optional[list[dict]] = None,
        inbound_audio: Optional[list[dict]] = None,
    ) -> None:
        """Run !ask spontaneously on behalf of the reactor's should_respond tool.

        Fires outside the normal dispatch request/response path — the reactor
        decided this message warrants a reply, so we run the writer model
        with `implicit_reason` set (which adds a system suffix telling it to
        bail freely) and send the result via signal_handler ourselves.

        `bot_override` lets the reactor's multi-bot routing pin the
        responder when the LLM picked a specific bot via `bot_slug`. An
        enabled override wins over the per-context default; otherwise we
        fall back to `_resolve_bot` so legacy single-bot behavior is
        preserved.

        `target_timestamp` is the Signal timestamp of the message being
        answered, used as the reply's message_timestamp and by the
        feedback archive.

        Errors are logged and swallowed; the reactor must never affect the
        rest of the bot.
        """
        if self.ask_command is None or self.signal_handler is None:
            logger.warning(
                "dispatch_implicit_ask: ask_command or signal_handler not wired"
            )
            return
        if policy is not None and not policy.allows_command("ask"):
            logger.info("dispatch_implicit_ask: !ask not allowed by policy; skipping")
            return

        def _resolve_responder():
            if bot_override is not None and getattr(bot_override, "enabled", True):
                return bot_override
            return self._resolve_bot(group_id, policy=policy)

        # Same ContextVar dance as dispatch(): the reactor's create_task
        # spawned this in a child task, but the reactor itself doesn't
        # set the transcript context (its own LLM call is not logged).
        # Set it here so the writer round downstream picks it up.
        if policy is not None and policy.id is not None:
            bot = _resolve_responder()
            transcript_on = (
                bool(getattr(policy, "transcript_logging_enabled", False))
                and policy.kind != "default"
            )
            set_active_transcript(ActiveContext(
                context_id=policy.id,
                context_label=policy.label or policy.key,
                transcript_logging_enabled=transcript_on,
                bot_id=getattr(bot, "id", None) if bot else None,
                sender_tail=(sender or "")[-4:],
                group_id=group_id,
                named=policy.kind != "default",
                llm=(policy.bot_llm or {}).get(getattr(bot, "id", None)),
            ))

        from .base import CommandContext
        # Pre-enrichment of the message happens inside ask_command; we feed
        # the raw message and let the existing pipeline handle it.
        # `args` carries the whole message as a single token: ask_command
        # falls back to `" ".join(args)` only when raw_message lacks a
        # space, and we don't want individual user words leaking into any
        # other arg-inspecting code path. The full message lives on
        # raw_message; the question is reconstructed from there.
        ctx = CommandContext(
            sender=sender,
            group_id=group_id,
            raw_message=f"{self.prefix}ask {message}",
            command="ask",
            args=[message] if message else [""],
            policy=policy,
            bot=_resolve_responder(),
            message_timestamp=target_timestamp,
            implicit_reason=reason or "(reactor flagged this as worth a reply)",
            # Media the reactor carried over from the inbound message.
            # `message` here is the descriptor text ("[voice note, 0:23]"),
            # so without these the writer would be answering a label.
            inbound_images=inbound_images or [],
            inbound_audio=inbound_audio or [],
        )

        get_audit_logger().info(
            f"{sender[-4:]} | implicit_ask {reason[:80]!r}"
        )

        try:
            result = await self.ask_command.execute(ctx)
        except Exception as e:
            logger.exception(f"Implicit ask execution failed: {e}")
            return

        # Bail gate: empty content or unsuccessful → silent. The writer model
        # is told (in the implicit-ask system suffix) it may stay silent by
        # returning empty content. Both branches publish a bus event so the
        # admin live feed can show the second-stage decision.
        sender_tail = (sender or "")[-4:]
        if not result or not result.success:
            logger.info("Implicit ask: writer bailed (unsuccessful result)")
            get_bus().publish(
                "reactor",
                decision="respond_bailed",
                sender_tail=sender_tail,
                group_id=group_id,
                text="unsuccessful result",
            )
            return
        text = (result.text or "").strip()
        if not text:
            logger.info("Implicit ask: writer bailed (empty content)")
            get_bus().publish(
                "reactor",
                decision="respond_bailed",
                sender_tail=sender_tail,
                group_id=group_id,
                text="empty content",
            )
            return

        # Route through the answering bot's handler so multi-phone
        # installs send from the right number. Falls back to the
        # legacy single handler when the pool isn't wired (tests).
        sender_handler = self.signal_handler
        if getattr(self, "signal_pool", None) is not None:
            sender_handler = self.signal_pool.for_bot(ctx.bot)
        if sender_handler is None:
            logger.warning("Implicit ask: no signal handler available")
            return
        try:
            sent_ts = await sender_handler.send_message(
                recipient=sender,
                message=result.text,
                group_id=None if result.dm_only else group_id,
                attachments=result.attachments,
                styled=result.styled,
            )
            if self.archive is not None:
                self.archive.capture_reply(
                    result=result, bot=ctx.bot, sender=sender,
                    group_id=None if result.dm_only else group_id,
                    sent_ts=sent_ts,
                    bot_phone=getattr(
                        getattr(sender_handler, "config", None),
                        "phone_number", None,
                    ),
                    kind="implicit", trigger_ts=target_timestamp,
                    trigger_text=message,
                )
            logger.info(
                f"Implicit ask: replied to ...{sender_tail} ({len(text)} chars)"
            )
            get_bus().publish(
                "reactor",
                decision="respond_sent",
                sender_tail=sender_tail,
                group_id=group_id,
                chars=len(text),
            )
        except Exception as e:
            logger.error(f"Failed to send implicit ask response: {e}")

    async def _maybe_augment(self, cmd_name: str, output_text: str, ctx) -> Optional[str]:
        """Return an LLM-generated augmentation string, or None to skip."""
        if self.llm_client is None or not self.settings_store:
            return None

        raw_list = self.settings_store.get("llm_augment_commands") or ""
        wanted = {c.strip().lower() for c in raw_list.split(",") if c.strip()}
        if cmd_name.lower() not in wanted:
            return None

        # Respect per-context policy (don't augment if the context disallows !ask).
        if ctx.policy is not None and not ctx.policy.allows_command("ask"):
            return None

        prompt = (
            self.settings_store.get("llm_augment_prompt")
            or "Add a brief (1-2 sentence) plain-language interpretation. No markdown."
        )

        try:
            # Build the messages directly so we can pass purpose=augment for
            # accurate metrics (LLMClient.chat doesn't take a purpose arg).
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Command: !{cmd_name}\n\nOutput:\n{output_text}"},
            ]
            msg = await self.llm_client.chat_messages(messages, purpose="augment")
            return (msg.get("content") or "").strip()
        except Exception as e:
            logger.warning(f"LLM augmentation for !{cmd_name} failed: {e}")
            return None
    
    def _find_closest_command(self, typo: str) -> Optional[str]:
        """Find closest command name using Levenshtein distance."""
        unique_commands = set(cmd.name for cmd in self.commands.values())
        best_match = None
        best_distance = float('inf')
        
        for cmd_name in unique_commands:
            distance = levenshtein_distance(typo.lower(), cmd_name.lower())
            if distance < best_distance and distance <= 2:  # Max 2 edits
                best_distance = distance
                best_match = cmd_name
        
        return best_match
    
    def get_commands(self) -> list[BaseCommand]:
        """Get unique list of registered commands"""
        seen = set()
        commands = []
        for cmd in self.commands.values():
            if cmd.name not in seen:
                seen.add(cmd.name)
                commands.append(cmd)
        return commands
    
    async def _handle_corn_easter_egg(self) -> Optional[CommandResult]:
        """
        Handle 'corn' easter egg - return Bitcoin price and chart.
        
        Inside joke: 'corn' = Bitcoin in the group chat.
        """
        try:
            # Get the chart command to access providers and chart generator
            chart_cmd = self.commands.get("chart")
            if not chart_cmd:
                # Fallback to price command if chart not available
                price_cmd = self.commands.get("price")
                if price_cmd:
                    from .base import CommandContext
                    ctx = CommandContext(
                        sender="corn_easter_egg",
                        group_id=None,
                        raw_message="corn",
                        command="price",
                        args=["BTC-USD"],
                    )
                    return await price_cmd.execute(ctx)
                return None
            
            # Get BTC quote
            quote = await chart_cmd.providers.get_quote("BTC-USD")
            
            # Get historical bars for last 24h candlestick chart
            # Crypto trades 24/7, so use "5d" period with 15m bars and slice to ~24h
            # (96 bars × 15min = 24 hours)
            bars = await chart_cmd.providers.get_historical("BTC-USD", period="5d", interval="15m")
            if len(bars) > 96:
                bars = bars[-96:]  # Last 24 hours
            
            # Calculate actual 24h change from historical bars
            if bars and len(bars) >= 2:
                start_price = bars[0].open
                end_price = bars[-1].close
                change_24h = end_price - start_price
                change_24h_pct = ((end_price / start_price) - 1) * 100 if start_price > 0 else 0
            else:
                change_24h = quote.change
                change_24h_pct = quote.change_percent
            
            # Generate candlestick chart with corrected 24h change
            from ..charts import ChartOptions
            options = ChartOptions(
                chart_type="candle",
                show_volume=True,
            )
            
            from ..executor import run_blocking
            generator = chart_cmd._get_generator()
            chart_b64 = await run_blocking(
                generator.generate,
                symbol="BTC-USD",
                bars=bars,
                period="24h",
                current_price=quote.price,
                change_percent=change_24h_pct,
                options=options,
                timeout=30.0,
            )
            
            # Calculate fun stats
            sats_per_dollar = int(100_000_000 / quote.price) if quote.price > 0 else 0
            
            # Price direction indicator (based on 24h change)
            if change_24h_pct > 3:
                mood = "Absolutely SHUCKING it"
                indicator = ">>>"
            elif change_24h_pct > 0:
                mood = "Growing nicely"
                indicator = ">"
            elif change_24h_pct > -3:
                mood = "Bit wilted"
                indicator = "v"
            else:
                mood = "Getting harvested"
                indicator = "vvv"
            
            # Format response with fun stats (no emojis, only unicode)
            lines = [
                "* * * CORN REPORT * * *",
                "",
                f"{indicator} ${quote.price:,.2f}",
                f"   {'+' if change_24h >= 0 else ''}{change_24h:,.2f} ({change_24h_pct:+.2f}% 24h)",
                "",
                f"Mood: {mood}",
                f"Sats per dollar: {sats_per_dollar:,}",
            ]
            
            # Add volume if available
            if quote.volume:
                vol_billions = quote.volume * quote.price / 1_000_000_000
                lines.append(f"24h Volume: ${vol_billions:.1f}B")
            
            lines.append("")
            lines.append("~~ stack sats ~~")
            
            logger.info("Corn easter egg triggered - returning BTC price and chart")
            
            return CommandResult(
                text="\n".join(lines),
                success=True,
                attachments=[chart_b64] if chart_b64 else None,
            )
            
        except Exception as e:
            logger.error(f"Corn easter egg error: {e}")
            # Silent failure - don't spam the chat with errors
            return None

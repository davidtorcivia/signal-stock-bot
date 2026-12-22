"""
Daily oracle worker (multi-oracle, per-context).

Each context (group) can have any number of oracles. The worker
iterates all enabled oracles, computes the soonest firing instant,
sleeps until then, and fires every oracle whose firing window has
opened. Each oracle is daily-cadence; only timing/kind varies.

Oracle kinds + delivery:
  tarot/iching   → call the existing command directly, replace the
                   header with a "today's oracle from <bot>" framing,
                   send the rendered image as an attachment.
  market_open/close, freeform → route through ask_command.execute so
                   the bot's full tool kit is available (price/news/
                   etc.) and the LLM writes the post.

Idempotency: `last_fired_at` is bumped after each post. On bot
restart, an oracle whose last_fired_at is within today's window for
its schedule is skipped — preventing the "bot crashed at 9:24:50,
restarts at 9:25:30, posts twice" scenario.

All errors are logged and swallowed. A failing oracle never affects
the rest of the worker or the bot.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import datetime as dt
import logging
from typing import Optional

from .commands.base import CommandContext
from .contexts.oracles import (
    ContextOracle,
    OracleStore,
    fire_allowed_on_day,
    next_fire_time,
    recent_fire_time,
)

logger = logging.getLogger(__name__)


# Headers from the existing tarot/iching commands that we strip and
# replace with the oracle framing. Keep these in sync if those
# commands ever change their default openers.
_DEFAULT_TAROT_HEADERS = (
    "✦ Your card:\n\n",
    "✦ Your card of the day:\n\n",
    "✦ Your card of the day (drawn earlier — same card all day):\n\n",
    "✦ Past · Present · Future:\n\n",
    "✦ Celtic Cross:\n\n",
)
_DEFAULT_ICHING_HEADERS = (
    "☷ Your hexagram:\n\n",
    "☷ Daily hexagram:\n\n",
    "☷ Yarrow stalks:\n\n",
)


def _replace_header(body: str, oracle_label: str, bot_name: str = "Bot") -> str:
    header = f"🌅 Today's oracle from {bot_name}"
    if oracle_label:
        header = f"{header} — {oracle_label}"
    header += ":"

    for h in (*_DEFAULT_TAROT_HEADERS, *_DEFAULT_ICHING_HEADERS):
        if body.startswith(h):
            return f"{header}\n\n{body[len(h):]}"
    return f"{header}\n\n{body}"


_MARKET_OPEN_PROMPT = (
    "It's just before US cash open. Write a brief pre-market check for "
    "the chat: where futures are pointing for the major indices "
    "(S&P 500 / Nasdaq / Dow), the most important scheduled event for "
    "today (earnings, Fed, CPI, etc., if any), and one specific thing "
    "to watch in the first hour. Keep it 2-4 sentences, conversational, "
    "no preamble. Use bot__price with ES=F, NQ=F and YM=F for futures, "
    "not ^GSPC, ^IXIC or ^DJI: before the open those still show "
    "yesterday's close. Use bot__news / web search for the day's events."
)

_MARKET_CLOSE_PROMPT = (
    "US markets just closed. Write a brief recap for the chat: how the "
    "major indices finished (S&P / Nasdaq / Dow with percent moves), "
    "one or two notable leaders or laggards, and any meaningful news "
    "that drove the tape. Keep it 2-4 sentences, conversational, no "
    "preamble. Use bot__price for indices and major movers; bot__news "
    "for context."
)


class DailyOracleWorker:
    """Long-lived async task that fires per-oracle on each oracle's schedule."""

    # Polling cadence when no enabled oracles exist — admin can flip
    # one on via the UI and the worker picks it up within 5 min.
    _IDLE_RECHECK_SECONDS = 300

    # Window after fire time during which we'll still post (handles
    # bot restarts that land a few seconds late). Anything later than
    # this is treated as a missed firing — wait for tomorrow.
    _LATE_FIRE_GRACE_SECONDS = 600  # 10 minutes

    def __init__(
        self,
        *,
        oracle_store: OracleStore,
        context_registry,
        tarot_command,
        iching_command,
        ask_command,
        signal_pool=None,
        signal_handler=None,
        bot_phone: str = "",
        bot_name: str = "Bot",
        bot_registry=None,
        llm_factory=None,
        wsb_service=None,
    ):
        self.store = oracle_store
        self.contexts = context_registry
        self.tarot = tarot_command
        self.iching = iching_command
        self.ask = ask_command
        self.signal_pool = signal_pool
        self.signal = signal_handler or (
            signal_pool.default() if signal_pool is not None else None
        )
        self.bot_phone = bot_phone or (
            signal_pool.default_phone if signal_pool is not None else ""
        )
        self.bot_name = bot_name or "Bot"
        # Optional — when wired, oracle ask calls stamp ctx.bot via the
        # context's pinned default or the registry's default-for-group.
        # Without it, ask_command falls back to the legacy single-bot
        # client (still correct for single-bot installs).
        self.bot_registry = bot_registry
        # Optional — wired for the wsb_digest oracle kind. llm_factory yields the
        # per-bot, tool-equipped deep-think client; wsb_service owns the crawl →
        # analyze → publish pipeline. Both None on single-bot/test installs that
        # don't use the WSB digest.
        self.llm_factory = llm_factory
        self.wsb_service = wsb_service

    async def run_forever(self) -> None:
        logger.info("Daily oracle worker started")
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                logger.info("Daily oracle worker cancelled")
                raise
            except Exception as e:
                logger.exception(f"Oracle worker tick failed: {e}")
                await asyncio.sleep(60)

    async def _tick(self) -> None:
        oracles = await self.store.list_enabled()
        now = dt.datetime.now(dt.timezone.utc)
        fireable = [o for o in oracles if not self._already_fired_today(o, now)]
        if not fireable:
            await asyncio.sleep(self._IDLE_RECHECK_SECONDS)
            return

        scheduled = [(next_fire_time(o, now), o) for o in fireable]
        scheduled.sort(key=lambda x: x[0])
        next_at, _ = scheduled[0]

        wait = max(0.0, (next_at - now).total_seconds())
        logger.info(
            f"Oracle worker: {len(fireable)} enabled, next at "
            f"{next_at.isoformat()} (in {wait/3600:.2f}h)"
        )
        # Cap the sleep at the idle recheck so newly-enabled oracles get
        # picked up within ~5 min instead of waiting until the previously-
        # nearest fire time.
        await asyncio.sleep(min(wait, float(self._IDLE_RECHECK_SECONDS)))

        # Re-list so any admin edits during the sleep apply to this firing
        # pass (e.g. enabled flipped off in the last few minutes).
        fresh = await self.store.list_enabled()
        now = dt.datetime.now(dt.timezone.utc)
        for oracle in fresh:
            if self._already_fired_today(oracle, now):
                continue
            # Nearest occurrence to `now` — same frame _already_fired_today
            # uses. The old form, next_fire_time(now - 1h), broke when the
            # -1h reference crossed a local-date boundary near UTC midnight
            # (the same bug class recent_fire_time was written to fix).
            try:
                fire_at = recent_fire_time(oracle, now)
            except Exception:
                continue
            # recent_fire_time ignores day-of-week (it's for idempotency); the
            # fire decision must apply the allowed-days gate itself, else a
            # weekdays-only market oracle fires on Saturday's 09:25 slot too.
            if not fire_allowed_on_day(oracle, fire_at):
                continue
            # Fire when that occurrence just passed and is within grace.
            delta = (now - fire_at).total_seconds()
            if 0 <= delta <= self._LATE_FIRE_GRACE_SECONDS:
                await self._fire_oracle(oracle)

    @staticmethod
    def _already_fired_today(
        oracle: ContextOracle, now: dt.datetime
    ) -> bool:
        """True if the oracle's last_fired_at lines up with the firing instant
        nearest to `now` in its local schedule frame. Prevents double-fire
        across bot restarts (or grace-window re-ticks) that land in the same
        window."""
        if not oracle.last_fired_at:
            return False
        try:
            # The occurrence nearest to `now`, NOT the one sharing now's UTC
            # calendar date: a 20:00 ET oracle fires at 00:00 UTC, so a
            # date-keyed lookup would point a day off and re-fire it. See
            # recent_fire_time.
            fire = recent_fire_time(oracle, now)
        except Exception:
            return False
        last = dt.datetime.fromtimestamp(oracle.last_fired_at, tz=dt.timezone.utc)
        # If last_fired is within ±12h of that instant we already posted it.
        # With the nearest occurrence chosen, the matching fire is within
        # minutes and any other occurrence is ~24h away, so 12h separates them
        # cleanly while tolerating the gap between the scheduled instant, the
        # late-fire grace window, and the post-run mark_fired stamp.
        return abs((last - fire).total_seconds()) <= 12 * 3600

    async def _fire_oracle(self, oracle: ContextOracle) -> None:
        ctx_policy = await self._lookup_context_for_oracle(oracle)
        if ctx_policy is None:
            logger.warning(
                f"Oracle #{oracle.id}: context_id {oracle.context_id} "
                f"not found, skipping"
            )
            return
        if ctx_policy.kind != "group":
            logger.warning(
                f"Oracle #{oracle.id}: context #{ctx_policy.id} is not a "
                f"group ({ctx_policy.kind}), skipping"
            )
            return
        group_id = ctx_policy.key

        try:
            if oracle.kind == "tarot":
                posted = await self._fire_tarot(oracle, ctx_policy, group_id)
            elif oracle.kind == "iching":
                posted = await self._fire_iching(oracle, ctx_policy, group_id)
            elif oracle.kind in ("market_open", "market_close", "freeform"):
                posted = await self._fire_llm_oracle(oracle, ctx_policy, group_id)
            elif oracle.kind == "wsb_digest":
                posted = await self._fire_wsb(oracle, ctx_policy, group_id)
            else:
                logger.warning(
                    f"Oracle #{oracle.id}: unknown kind {oracle.kind!r}"
                )
                return
        except Exception as e:
            logger.exception(f"Oracle #{oracle.id} fire failed: {e}")
            return

        # Only stamp the slot when a post actually went out. A transient
        # LLM/provider failure (e.g. DeepSeek HTTP 520) returns False from
        # the inner helper after logging a warning; leaving last_fired_at
        # untouched lets the next worker tick retry within the late-fire
        # grace window instead of silently burning the day's slot.
        if not posted:
            return
        await self.store.mark_fired(oracle.id, dt.datetime.now(dt.timezone.utc).timestamp())

    async def _lookup_context_for_oracle(self, oracle: ContextOracle):
        if self.contexts is None:
            return None
        return await self.contexts.get(oracle.context_id)

    async def _fire_tarot(self, oracle, ctx_policy, group_id) -> bool:
        ctx = self._synth_ctx(group_id, ctx_policy, "!tarot", "tarot")
        result = await self.tarot.execute(ctx)
        return await self._post_command_result(result, oracle, group_id, ctx_policy)

    async def _fire_iching(self, oracle, ctx_policy, group_id) -> bool:
        ctx = self._synth_ctx(group_id, ctx_policy, "!iching", "iching")
        result = await self.iching.execute(ctx)
        return await self._post_command_result(result, oracle, group_id, ctx_policy)

    async def _fire_llm_oracle(self, oracle, ctx_policy, group_id) -> bool:
        if self.ask is None:
            logger.warning(
                f"Oracle #{oracle.id}: ask_command not wired, skipping"
            )
            return False
        prompt = self._llm_prompt_for(oracle)
        ctx = self._synth_ctx(
            group_id, ctx_policy, f"!ask {prompt}", "ask",
            args=[prompt],
        )
        ctx.history_text = f"[scheduled post: {self._oracle_header(oracle).rstrip(':')}]"
        result = await self.ask.execute(ctx)
        if not result or not result.success:
            logger.warning(
                f"Oracle #{oracle.id}: ask returned unsuccessful: "
                f"{getattr(result, 'text', '(none)')!r}"
            )
            return False
        body = result.text or ""
        # Headline so the chat sees this is a scheduled oracle, not a
        # passing comment.
        header = self._oracle_header(oracle)
        if not body.startswith(header):
            body = f"{header}\n\n{body}"
        sender_handler = self._sender_for(ctx_policy)
        if sender_handler is None:
            logger.warning(
                f"Oracle #{oracle.id}: no signal handler available; "
                f"skipping post"
            )
            return False
        await sender_handler.send_message(
            recipient="",
            message=body,
            group_id=group_id,
            attachments=result.attachments,
            styled=getattr(result, "styled", False),
        )
        logger.info(
            f"Oracle #{oracle.id} ({oracle.kind}) posted to ...{group_id[-8:]}"
        )
        return True

    async def _produce_wsb(self, ctx_policy, group_id):
        """Run the WSB pipeline (crawl → deep-think analysis → publish the
        static read). Does NOT post to chat. Returns (payload, error_str);
        payload is None on any failure with a human-readable reason."""
        if self.wsb_service is None:
            return None, "wsb_service not wired"
        bot = self._resolve_bot(ctx_policy)
        dt_client = self._deep_think_for(bot)
        if dt_client is None:
            return None, "no deep-think client (llm_factory unwired)"
        # caller_ctx carries the group's policy so deep-think's bot tools
        # (price/news) can actually execute for the live cross-check.
        # The result goes on a public page, so the tools that read this
        # group's messages and memories, which need a group's own policy,
        # are withheld.
        policy = copy.copy(ctx_policy)
        policy.kind = "default"
        caller_ctx = self._synth_ctx(group_id, policy, "wsb digest", "wsb")
        bot_name = (getattr(bot, "display_name", None) if bot else None) or self.bot_name or "Sigil"
        payload = await self.wsb_service.run(
            deep_think_client=dt_client, caller_ctx=caller_ctx, bot_name=bot_name
        )
        if payload is None:
            return None, "digest produced nothing (empty crawl or deep-think unavailable)"
        return payload, None

    async def _post_wsb(self, ctx_policy, group_id, payload, header: str) -> bool:
        """Post the teaser + link card to the chat. Returns True only when a
        message actually went out."""
        if self.wsb_service is None:
            return False
        # Lead the chat message with the model's TLDR (a brief day-summary in the
        # same voice); the link's own preview card carries the teaser/headline.
        blurb = payload.tldr or payload.teaser or payload.headline
        body = f"{header}\n\n{blurb}"
        if payload.page_url:
            body = f"{body}\n\n{payload.page_url}"
        sender_handler = self._sender_for(ctx_policy)
        if sender_handler is None:
            logger.warning("WSB digest: no signal handler available; not posting")
            return False
        # Attach the OG card so an image rides with the post — signal-cli does
        # not fetch og:image for bot-sent links, so the page's meta tags alone
        # never produce an in-chat preview. The page still carries og:image for
        # link unfurls elsewhere.
        attachments = None
        if payload.og_png:
            attachments = [base64.b64encode(payload.og_png).decode("ascii")]
        await sender_handler.send_message(
            recipient="", message=body, group_id=group_id,
            attachments=attachments, styled=False,
        )
        await self._note_post(ctx_policy, group_id, body)
        await self.wsb_service.mark_posted(payload.date, True)
        return True

    async def _note_post(self, policy, group_id: str, body: str) -> None:
        """Let the model see a post it didn't write through !ask."""
        if self.ask is not None:
            bot = self._resolve_bot(policy)
            await self.ask.record_post(group_id, body, getattr(bot, "id", None))

    async def _fire_wsb(self, oracle, ctx_policy, group_id) -> bool:
        """wsb_digest oracle: produce the digest + publish, then post a teaser
        + link. Returns True ONLY when a message went out (mark_fired contract)."""
        payload, err = await self._produce_wsb(ctx_policy, group_id)
        if payload is None:
            logger.warning(f"Oracle #{oracle.id}: wsb digest skipped — {err}")
            return False
        posted = await self._post_wsb(
            ctx_policy, group_id, payload, self._oracle_header(oracle)
        )
        if posted:
            logger.info(
                f"Oracle #{oracle.id} (wsb_digest) posted to ...{group_id[-8:]}"
            )
        return posted

    async def run_wsb_now(self, context_id: int, *, post_to_chat: bool = True) -> dict:
        """Admin-triggered manual run for a context. Crawls, analyzes, and
        publishes the static page/index/og; optionally posts the teaser + link
        to the chat. Never raises — returns a status dict for logging/flashing."""
        try:
            ctx_policy = await self.contexts.get(context_id) if self.contexts else None
            if ctx_policy is None or getattr(ctx_policy, "kind", None) != "group":
                return {"ok": False, "error": "context not found or not a group"}
            group_id = ctx_policy.key
            payload, err = await self._produce_wsb(ctx_policy, group_id)
            if payload is None:
                return {"ok": False, "error": err}
            posted = False
            if post_to_chat:
                posted = await self._post_wsb(
                    ctx_policy, group_id, payload, "📊 WSB daily:"
                )
            logger.info(
                f"Admin WSB run for context #{context_id}: page={payload.page_url} "
                f"posted={posted}"
            )
            return {
                "ok": True, "page_url": payload.page_url,
                "headline": payload.headline, "posted": posted,
                "charts": payload.chart_count,
            }
        except Exception as e:
            logger.exception(f"run_wsb_now failed for context #{context_id}: {e}")
            return {"ok": False, "error": str(e)}

    def _deep_think_for(self, bot):
        """Per-bot deep-think client from the shared factory (cached, with
        bot_tools + mcp_manager already attached). Falls back to the legacy
        global client when no bot is resolved; None if the factory is unwired."""
        if self.llm_factory is None:
            return None
        bot_id = getattr(bot, "id", None) if bot is not None else None
        return self.llm_factory.get_deep_think(bot_id)

    @staticmethod
    def _llm_prompt_for(oracle: ContextOracle) -> str:
        if oracle.kind == "market_open":
            return _MARKET_OPEN_PROMPT
        if oracle.kind == "market_close":
            return _MARKET_CLOSE_PROMPT
        return (oracle.prompt or "").strip()

    @staticmethod
    def _oracle_header(oracle: ContextOracle) -> str:
        prefix_by_kind = {
            "market_open": "🔔 Pre-market check",
            "market_close": "🔔 Closing recap",
            "freeform": "🌅 Today's oracle",
            "wsb_digest": "📊 WSB daily",
        }
        head = prefix_by_kind.get(oracle.kind, "🌅 Today's oracle")
        if oracle.label:
            head = f"{head} — {oracle.label}"
        return f"{head}:"

    def _synth_ctx(
        self,
        group_id: str,
        policy,
        raw_message: str,
        command: str,
        args: Optional[list[str]] = None,
    ) -> CommandContext:
        oracle_bot = self._resolve_bot(policy)
        sender_phone = (
            (oracle_bot.signal_phone if oracle_bot else None)
            or self.bot_phone
            or ""
        )
        return CommandContext(
            sender=sender_phone,
            group_id=group_id,
            raw_message=raw_message,
            command=command,
            args=args or [],
            policy=policy,
            bot=oracle_bot,
        )

    def _resolve_bot(self, policy):
        """Mirror the dispatcher's resolution: per-context pin first,
        then registry's default-for-group. Oracles only fire in
        groups, so we never need the DM path."""
        if self.bot_registry is None:
            return None
        pinned = getattr(policy, "default_bot_id", None)
        if pinned is not None:
            bot = self.bot_registry.get_sync(pinned)
            if bot and bot.enabled:
                return bot
        return self.bot_registry.default_for_kind_sync("group")

    def _sender_for(self, policy):
        """Pick the handler that should post this oracle. Multi-phone:
        route through the resolved bot's phone. Single-handler fallback:
        the legacy `self.signal` from before the pool wiring landed."""
        if self.signal_pool is not None:
            return self.signal_pool.for_bot(self._resolve_bot(policy))
        return self.signal

    async def _post_command_result(
        self, result, oracle: ContextOracle, group_id: str, policy=None
    ) -> bool:
        if not result or not result.success:
            logger.warning(
                f"Oracle #{oracle.id}: command returned unsuccessful: "
                f"{getattr(result, 'text', '(none)')!r}"
            )
            return False
        body = _replace_header(result.text or "", oracle.label, self.bot_name)
        sender_handler = self._sender_for(policy)
        if sender_handler is None:
            logger.warning(
                f"Oracle #{oracle.id}: no signal handler available; "
                f"skipping post"
            )
            return False
        await sender_handler.send_message(
            recipient="",
            message=body,
            group_id=group_id,
            attachments=result.attachments,
            styled=False,
        )
        await self._note_post(policy, group_id, body)
        logger.info(
            f"Oracle #{oracle.id} ({oracle.kind}) posted to ...{group_id[-8:]}"
        )
        return True

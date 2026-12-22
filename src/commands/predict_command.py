"""
Prediction commands.

  !predict <claim> by <when>     create
  !predictions [name | me]       list open
  !resolve <id> right|wrong|unclear [reason]   manually mark
  !leaderboard                   group accuracy ranking

Parser strategy:
  1. Try a regex extraction for stock-shape predictions
     (`<TICKER> (above|below|over|under|>|<) $<num> by <date>`).
     Cheap, deterministic, covers the most common case.
  2. Fall back to LLM-based extraction for free-form claims. The LLM
     returns JSON with claim text, deadline, and (when applicable) a
     ticker / threshold / direction tuple for auto-resolution.
  3. If both fail, store the prediction unstructured but only if a
     deadline was parseable from the text — otherwise reject so the
     user has to add one.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from typing import Optional
from zoneinfo import ZoneInfo

import dateparser

# Timezone for reading deadlines and for the "no same-day predictions" rule.
# We anchor to ET because the bot's home TZ is ET (see llm/client.py) and
# most users are US-based; there's no per-user TZ stored to do anything finer.
_PREDICTION_DAY_TZ = ZoneInfo("America/New_York")

from ..database import hash_phone
from ..predictions import (
    PredictionStore,
    STATUS_PENDING,
    VALID_VERDICTS,
    VERDICT_EMOJI,
)
from ..utils import resolve_offline
from .base import BaseCommand, CommandContext, CommandResult
from .name_command import name_hint

logger = logging.getLogger(__name__)


# Stock-shape predictions — cover the common form deterministically before
# we pay for an LLM call. Examples that match:
#   AAPL above $200 by June 1
#   $TSLA below 250 by 2026-08-01
#   NVDA > $500 by EOY
_STOCK_RE = re.compile(
    r"""
    \$?(?P<ticker>[A-Z]{1,5}(?:[-.][A-Z]{1,5})?)
    \s+(?P<dir>above|below|over|under|>=?|<=?)
    \s*\$?\s*(?P<thresh>\d+(?:\.\d+)?)
    \s+by\s+(?P<when>.+)
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)

_DIRECTION_MAP = {
    "above": "above", "over": "above", ">": "above", ">=": "above",
    "below": "below", "under": "below", "<": "below", "<=": "below",
}


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


_DATEPARSER_SETTINGS = {
    "PREFER_DATES_FROM": "future",   # "by June 1" in May → this June; in July → next June
    "RETURN_AS_TIMEZONE_AWARE": True,
    "TIMEZONE": "America/New_York",
    "TO_TIMEZONE": "America/New_York",
}

# The deadline names a time of day, so it isn't moved to the close.
_HAS_CLOCK_TIME = re.compile(
    r"\d:\d\d|\d\s*[ap]\.?m\b|\d\s*(?:h|hrs?|mins?)\b|\bhours?\b|\bminutes?\b"
    r"|\bnoon\b|\b(?:morning|afternoon|evening|night)\b",
    re.IGNORECASE,
)

# How a model writes "that day" when asked for a UTC timestamp. Read as an
# instant it would be the evening before in ET.
_MIDNIGHT_UTC_DATE = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ]00:00(?::00(?:\.0+)?)?\s*(?:Z|UTC|\+00:00)", re.IGNORECASE,
)


def _at_close(day: dt.datetime) -> dt.datetime:
    """16:15 ET that day: the close, plus time for the price to settle."""
    return day.replace(hour=16, minute=15, second=0, microsecond=0)


# Patterns that signal the user explicitly meant a future year, so the
# year-bump correction below shouldn't undo it. Anything matching one
# of these stays at whatever year dateparser produced.
_EXPLICIT_FUTURE_YEAR_RE = re.compile(
    r"\b(?:"
    r"(?:19|20)\d{2}"                  # 4-digit year, e.g. "2027"
    r"|next\s+year"
    r"|in\s+\d+\s+years?"
    r"|(?:a|one)\s+year\s+from"        # "a year from now"
    r")\b",
    re.IGNORECASE,
)


def _has_explicit_future_year(text: str) -> bool:
    return bool(_EXPLICIT_FUTURE_YEAR_RE.search(text or ""))

_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}

# "next Friday", "this Monday", "Friday" — dateparser handles weekday names
# unevenly across versions. We resolve them ourselves to the next future
# occurrence.
_WEEKDAY_RE = re.compile(
    r"^(?:(?P<qualifier>next|this|coming)\s+)?(?P<day>"
    + "|".join(sorted(_WEEKDAYS.keys(), key=len, reverse=True))
    + r")$",
    re.IGNORECASE,
)


def _resolve_weekday(text: str) -> Optional[dt.datetime]:
    m = _WEEKDAY_RE.match(text.strip())
    if not m:
        return None
    target_dow = _WEEKDAYS[m.group("day").lower()]
    now = _utc_now().astimezone(_PREDICTION_DAY_TZ)
    days_ahead = (target_dow - now.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7  # "Friday" said on Friday means next Friday
    if (m.group("qualifier") or "").lower() == "next" and days_ahead < 7:
        # "next Friday" said on Sunday traditionally means the Friday of
        # the *following* week — bump if we'd otherwise resolve to this week.
        days_ahead += 7
    return _at_close(now + dt.timedelta(days=days_ahead))


def _parse_deadline(text: str) -> Optional[float]:
    """Parse a deadline expression into a UTC unix timestamp.

    Uses `dateparser` which natively handles relative phrases ("tomorrow",
    "in 2 weeks", "next Friday") as well as ISO/named dates. EOY/EOM/EOW
    are handled explicitly because dateparser doesn't recognize them.
    Everything is read in ET, and a missing time of day means just after
    the NY market close.
    """
    text = text.strip()
    if not text:
        return None

    now = _utc_now().astimezone(_PREDICTION_DAY_TZ)
    upper = text.upper().replace(" ", "")
    if upper in ("EOY", "ENDOFYEAR", "ENDOFTHEYEAR"):
        return _at_close(now.replace(month=12, day=31)).timestamp()
    if upper in ("EOM", "ENDOFMONTH"):
        next_month = now.replace(day=28) + dt.timedelta(days=4)
        last = next_month - dt.timedelta(days=next_month.day)
        return _at_close(last).timestamp()
    if upper in ("EOW", "ENDOFWEEK"):
        days_to_friday = (4 - now.weekday()) % 7 or 7
        return _at_close(now + dt.timedelta(days=days_to_friday)).timestamp()

    # Weekday phrases — dateparser is unreliable on these
    weekday_match = _resolve_weekday(text)
    if weekday_match is not None:
        return weekday_match.timestamp()

    date_only = _MIDNIGHT_UTC_DATE.fullmatch(text)
    if date_only:
        text = date_only.group(1)

    try:
        parsed = dateparser.parse(text, settings={
            **_DATEPARSER_SETTINGS, "RELATIVE_BASE": now.replace(tzinfo=None),
        })
    except Exception:
        return None
    if parsed is None:
        return None
    # Ensure a timezone even if dateparser elided it somehow. dateparser's own
    # tzinfo has a fixed offset, so go through ET proper either way.
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_PREDICTION_DAY_TZ)
    parsed = parsed.astimezone(_PREDICTION_DAY_TZ)
    # Without a stated time dateparser gives midnight for a date, and the
    # current time of day for "tomorrow" or "in 2 days".
    midnight = parsed.hour == 0 and parsed.minute == 0 and parsed.second == 0
    if midnight or not _HAS_CLOCK_TIME.search(text):
        parsed = _at_close(parsed)

    # Year-bump correction: dateparser's `PREFER_DATES_FROM: future`
    # mis-handles "Month Day" said on that day — it
    # bumps to NEXT year (e.g. "April 29" said at 02:00 on
    # April 29 → April 29, 2027 instead of 2026). When the parsed
    # date is more than 6 months out AND the user didn't explicitly
    # mention a future year, prefer the same-year interpretation if
    # it's still in the future after applying the close default.
    if (parsed - now).days > 180 and not _has_explicit_future_year(text):
        candidate = parsed.replace(year=parsed.year - 1)
        if candidate > now:
            parsed = candidate

    if parsed <= now:
        return None
    return parsed.timestamp()


def _price_symbol(raw: str) -> str:
    """The symbol to quote at the deadline: "btc" and "BTC" → BTC-USD.

    Takes the ticker as it was typed, since lower-case "gold" is the metal
    and upper-case GOLD a stock.
    """
    known = resolve_offline(raw)
    return known[0] if known else raw.upper()


def _parse_stock_shape(text: str) -> Optional[dict]:
    m = _STOCK_RE.match(text.strip())
    if not m:
        return None
    when_ts = _parse_deadline(m.group("when"))
    if when_ts is None:
        return None
    direction = _DIRECTION_MAP.get(m.group("dir").lower())
    if direction is None:
        return None
    return {
        "claim": text.strip(),
        "deadline_utc": when_ts,
        "ticker": _price_symbol(m.group("ticker")),
        "threshold": float(m.group("thresh")),
        "direction": direction,
    }


_DEADLINE_TRIGGERS = (
    "by ", " on ", " in ", " before ", "until ", "until: ",
)
_HAS_DATE_SHAPE = re.compile(
    r"""
    \b(\d{4}-\d{1,2}-\d{1,2}      # ISO 2026-06-01
    |\d{1,2}/\d{1,2}              # 6/1 or 6/1/2026
    |jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec  # named month prefix
    |today|tomorrow|tonight|next |this |coming        # relative
    |EOY|EOM|EOW                  # shortcut tokens
    |\d+\s*(?:day|week|month|year)s?\b)               # "in 2 weeks"
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _has_any_deadline(text: str) -> bool:
    """Cheap pre-flight: does the text plausibly contain a deadline?

    Used to skip the LLM extraction round-trip when the user obviously
    forgot to specify one. Returns True on a soft signal — the actual
    parse may still fail, in which case we fall through to the LLM.
    """
    low = text.lower()
    if any(t in low for t in _DEADLINE_TRIGGERS):
        return True
    if _HAS_DATE_SHAPE.search(text):
        return True
    return False


_LLM_EXTRACT_PROMPT = """\
Extract a prediction's structured fields from the user's claim. Reply with \
ONLY a JSON object. No preamble, no explanation.

Fields:
  - claim: the predicted statement (string), with the deadline phrase removed
  - deadline: ISO 8601 UTC timestamp of the deadline (string), or null if \
the user gave none
  - ticker: stock ticker if the claim is about a stock price, else null
  - threshold: numeric price threshold if the claim is about a stock, else null
  - direction: "above" or "below" if the claim is about a stock, else null

Rules:
  - If you can't pin down a deadline, return deadline: null. Don't invent one.
  - Don't ticker-extract unless the claim is genuinely about a stock price.
    "Apple has a great quarter" is not a price claim — leave ticker null.
  - Always return well-formed JSON."""


async def _llm_extract(llm_client, raw: str) -> Optional[dict]:
    """LLM-based fallback parser. Returns None on any failure."""
    if llm_client is None:
        return None
    try:
        if not llm_client.status().get("ready"):
            return None
    except Exception:
        return None

    try:
        msg = await llm_client.chat_messages(
            messages=[
                {"role": "system", "content": _LLM_EXTRACT_PROMPT},
                {"role": "user", "content": raw},
            ],
            overrides={"max_tokens": 8000, "temperature": 0.2},
            suppress_response_style=True,
            purpose="predict_extract",
        )
    except Exception as e:
        logger.debug(f"predict: LLM extract failed: {e}")
        return None

    content = (msg.get("content") or "").strip()
    # Strip code fences the LLM might wrap around the JSON
    fence = re.search(r"\{.*\}", content, re.DOTALL)
    if not fence:
        return None
    try:
        parsed = json.loads(fence.group(0))
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None

    deadline_str = parsed.get("deadline")
    deadline_utc = None
    if isinstance(deadline_str, str) and deadline_str:
        deadline_utc = _parse_deadline(deadline_str)
    if deadline_utc is None:
        return None  # without a deadline we can't auto-resolve; reject

    out = {
        "claim": (parsed.get("claim") or raw).strip(),
        "deadline_utc": deadline_utc,
        "ticker": None,
        "threshold": None,
        "direction": None,
    }
    ticker = parsed.get("ticker")
    threshold = parsed.get("threshold")
    direction = parsed.get("direction")
    if (
        isinstance(ticker, str) and ticker
        and isinstance(threshold, (int, float))
        and isinstance(direction, str)
        and direction.lower() in ("above", "below")
    ):
        out["ticker"] = _price_symbol(ticker.strip())
        out["threshold"] = float(threshold)
        out["direction"] = direction.lower()
    return out


def _format_remaining(deadline_utc: float) -> str:
    delta = deadline_utc - _utc_now().timestamp()
    if delta <= 0:
        return "due"
    days = delta / 86400
    if days >= 1:
        return f"{int(round(days))}d"
    hours = delta / 3600
    if hours >= 1:
        return f"{int(round(hours))}h"
    return "<1h"


def _format_deadline(deadline_utc: float) -> str:
    return dt.datetime.fromtimestamp(deadline_utc, tz=_PREDICTION_DAY_TZ).strftime("%Y-%m-%d")


def _deadline_is_future_day(deadline_utc: float) -> bool:
    """True iff the deadline's ET calendar date is strictly after today's ET date.

    The "same-day predictions don't count" rule: a forecast made the
    morning of the close it's predicting isn't a forecast. The boundary
    is the ET calendar day so 9pm-tonight predictions about
    tomorrow's-close are still allowed (they cross midnight ET).
    """
    now_date = dt.datetime.now(_PREDICTION_DAY_TZ).date()
    deadline_date = dt.datetime.fromtimestamp(
        deadline_utc, tz=_PREDICTION_DAY_TZ,
    ).date()
    return deadline_date > now_date


async def extract_prediction(text: str, llm_client=None) -> tuple[Optional[dict], Optional[str]]:
    """Public wrapper around the predict-parser pipeline.

    Returns `(parsed, error)` where exactly one is non-None: the parsed
    prediction dict (claim, deadline_utc, optional ticker/threshold/direction)
    on success, or a human-readable error string on failure. Used by both
    `PredictCommand.execute` (via inline calls) and the LLM-facing
    `predict_self` tool so the two paths stay in sync.
    """
    raw = (text or "").strip()
    if not raw:
        return None, (
            "Tell me what you're predicting and by when. "
            "Example: AAPL above $200 by June 1"
        )
    parsed = _parse_stock_shape(raw)
    if parsed is None and not _has_any_deadline(raw):
        return None, (
            "I couldn't find a deadline in that. Add `by <date>` "
            "(e.g. `by June 1`, `by 2026-09-01`, `by EOY`)."
        )
    if parsed is None:
        parsed = await _llm_extract(llm_client, raw)
    if parsed is None:
        return None, (
            "I couldn't pin down what you're predicting or when. Try "
            "`<claim> by <date>`."
        )
    if not _deadline_is_future_day(parsed["deadline_utc"]):
        return None, (
            "Deadline must be tomorrow (ET) or later — same-day "
            "predictions don't count. Push it out to a future date."
        )
    return parsed, None


# LLM tool schema — exposed to the writer model in groups when a
# PredictionStore is wired and the per-context policy allows the !predict
# command. Intentionally distinct from `bot__predict` (which logs a
# prediction on behalf of the human asker) — this one authors as the bot
# itself, so Sigil's own forecasts land on the leaderboard separately.
PREDICT_SELF_TOOL = {
    "type": "function",
    "function": {
        "name": "predict_self",
        "description": (
            "Log YOUR OWN (the bot's) prediction. Use this when you want "
            "to put YOUR forecast on record — \"I think AAPL hits $250 "
            "by Friday\" — distinct from `bot__predict` which logs a "
            "prediction for the human who asked. Your predictions land "
            "on the leaderboard under your bot name, alongside humans, "
            "and auto-resolve at the deadline.\n\n"
            "Format the claim like a user would: \"<claim> by <date>\". "
            "Stock-shape claims auto-resolve via live price "
            "(\"AAPL above $200 by June 1\"); free-form claims get "
            "judged by the LLM at the deadline. Always include a "
            "concrete deadline — vague ones get rejected.\n\n"
            "When to use: you've made a substantive forecast in chat "
            "and want to commit to it, or a human dared you to put "
            "your money where your mouth is. Skip for hedged language "
            "(\"probably\", \"might\") — only stake actual claims."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "claim": {
                    "type": "string",
                    "description": (
                        "Full prediction text including the deadline, "
                        "exactly as you'd write it after !predict. "
                        "Examples: \"AAPL above $250 by next Friday\", "
                        "\"the Fed cuts 25bp at the next meeting by "
                        "2026-06-12\", \"Bitcoin under $80k by EOM\"."
                    ),
                },
            },
            "required": ["claim"],
        },
    },
}


PREDICT_UPDATE_TOOL = {
    "type": "function",
    "function": {
        "name": "predict_update",
        "description": (
            "Revise the claim or deadline of a still-pending prediction "
            "within 15 minutes of its creation. Past that grace window "
            "the prediction is locked to preserve leaderboard integrity "
            "— admins can still edit via the dashboard, but the LLM "
            "can't.\n\n"
            "Use this when the original logging mis-extracted something "
            "(wrong year, wrong threshold, wrong ticker) or when the "
            "predictor immediately wants to revise their own claim. The "
            "predictor's identity (user_hash + label) is preserved — "
            "this only changes WHAT was predicted, not WHO predicted "
            "it. To change the predictor, cancel and repredict.\n\n"
            "Pass the same `<claim> by <date>` shape as predict_self / "
            "predict_for; the new claim re-runs through the parser so "
            "stock-shape claims still auto-resolve.\n\n"
            "Reject cases (returned to you as ERROR strings, not raised): "
            "no such id, already resolved or expired, older than 15 "
            "minutes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "integer",
                    "description": (
                        "Prediction id from the original "
                        "`Logged prediction #N` confirmation or "
                        "!predictions output."
                    ),
                },
                "claim": {
                    "type": "string",
                    "description": (
                        "Full revised prediction text including the "
                        "deadline. Examples: \"SPY closes below $711 by "
                        "2026-04-29\", \"TDW above $94 by May 12\"."
                    ),
                },
            },
            "required": ["id", "claim"],
        },
    },
}


PREDICT_FOR_TOOL = {
    "type": "function",
    "function": {
        "name": "predict_for",
        "description": (
            "Log a prediction on behalf of a SPECIFIC OTHER chat member "
            "who just stated one. Use when somebody else in the chat "
            "commits to a forecast aloud and you want it tracked under "
            "THEIR name (so it lands on their leaderboard row, not "
            "yours and not the asker's).\n\n"
            "Trigger pattern: \"<Person> just said <claim>\", or "
            "\"<Person> says X by Y\", or the asker says \"log "
            "<Person>'s prediction\". The prediction text comes from "
            "what that person actually said in the group_context — "
            "DON'T invent a claim or pick a deadline they didn't "
            "specify. If the deadline is vague (\"tomorrow\", \"by "
            "Friday\"), pin it to a concrete calendar date in the "
            "claim text before calling.\n\n"
            "Distinct from: `predict_self` (your own forecast), "
            "`bot__predict` (logs as the asker — only correct when "
            "the asker IS the predictor). Wrong tool choice puts the "
            "win/loss on the wrong person's leaderboard row.\n\n"
            "Subject can be a registered name (\"Anthony\") or a "
            "phone tail (\"...4810\") if the person isn't named in "
            "the registry. Free-text labels and \"this chat\" are "
            "rejected — predictions need a real chat member."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": (
                        "Who the prediction is FOR. Either a registered "
                        "name as it appears in [Name, ...] brackets in "
                        "group_context (e.g. \"Anthony\"), or the phone "
                        "tail form (e.g. \"...4810\"). Must resolve to "
                        "a real chat member."
                    ),
                },
                "claim": {
                    "type": "string",
                    "description": (
                        "Full prediction text including the deadline. "
                        "Examples: \"SPY closes below $710 by 2026-04-29\", "
                        "\"TDW above $94 by May 5\", \"Bitcoin under "
                        "$80k by EOM\"."
                    ),
                },
            },
            "required": ["subject", "claim"],
        },
    },
}


class PredictCommand(BaseCommand):
    name = "predict"
    aliases = ["bet", "forecast"]
    description = "Log a prediction with a deadline; bot follows up at the date."
    usage = "!predict <claim> by <when>"
    help_explanation = (
        "Logs a dated prediction. Examples: `!predict AAPL above $200 by "
        "June 1`, `!predict Trump wins the election by 2026-11-04`. "
        "At the deadline I'll check or ask the group, then update your "
        "leaderboard score."
    )

    def __init__(self, store: PredictionStore, llm_client=None, name_registry=None):
        self.store = store
        self.llm = llm_client
        self.name_registry = name_registry

    def _label(self, phone: str) -> str:
        if self.name_registry is not None:
            return self.name_registry.label_for(phone)
        return f"...{(phone or '')[-4:]}"

    async def execute(self, ctx: CommandContext) -> CommandResult:
        raw = " ".join(ctx.args).strip()
        parsed, err = await extract_prediction(raw, llm_client=self.llm)
        if err is not None:
            return CommandResult.error(err)
        assert parsed is not None  # extract_prediction guarantees this when err is None

        label = self._label(ctx.sender)
        try:
            pred_id = await self.store.create(
                user_hash=hash_phone(ctx.sender),
                user_label=label,
                group_id=ctx.group_id,
                context_key=ctx.context_key(),
                claim=parsed["claim"],
                deadline_utc=parsed["deadline_utc"],
                ticker=parsed.get("ticker"),
                threshold=parsed.get("threshold"),
                direction=parsed.get("direction"),
            )
        except Exception as e:
            logger.exception(f"predict: store.create failed: {e}")
            return CommandResult.error("Couldn't save the prediction.")

        pretty_deadline = _format_deadline(parsed["deadline_utc"])
        kind_note = ""
        if parsed.get("ticker"):
            kind_note = (
                f"\n  Auto-resolves: {parsed['ticker']} {parsed['direction']} "
                f"${parsed['threshold']:g}"
            )
        return CommandResult.ok(
            f"✓ #{pred_id} logged: \"{parsed['claim']}\"\n"
            f"  Due {pretty_deadline}{kind_note}\n"
            f"  Anyone can `!resolve {pred_id} right|wrong|unclear` later."
            f"{name_hint(ctx, label)}"
        )


def live_label(name_registry, user_hash: str, fallback: str) -> str:
    """Prefer the registry's current name over the stored label.

    Stored labels freeze at prediction-creation time; if a user
    registers a name (or changes it) afterwards, lists should reflect
    that without having to resolve every old row.
    """
    if name_registry is not None:
        cached = name_registry._cache.get(user_hash)
        if cached:
            return cached
    return fallback or "(unknown)"


# How the signal handler writes a tapped @mention into the text.
_MENTION_RE = re.compile(r"^\[@mention: (.+)\]$")


class PredictionsCommand(BaseCommand):
    name = "predictions"
    aliases = ["preds", "mybets"]
    description = "List this chat's open predictions, or one person's."
    usage = "!predictions [name | me]"
    help_explanation = (
        "Shows everyone's open predictions in this chat, soonest deadline "
        "first. With a name or `@user`, shows theirs and their record so "
        "far; `me` shows yours. For everyone's record, see !leaderboard."
    )
    MAX_ROWS = 20

    def __init__(self, store: PredictionStore, name_registry=None):
        self.store = store
        self.name_registry = name_registry

    async def execute(self, ctx: CommandContext) -> CommandResult:
        raw = " ".join(ctx.args).strip()
        mention = _MENTION_RE.match(raw)
        name = (mention.group(1) if mention else raw).lstrip("@").strip()
        if not name and ctx.command == "mybets":
            name = "me"

        open_here = await self.store.list_open(ctx.context_key())
        if not name:
            return self._render(
                "Open predictions here", open_here, with_names=True, mine=True,
            )

        # Look among the people with predictions here, which also covers
        # the bots and anyone without a registered name ("...4137").
        people = [
            (live_label(self.name_registry, r["user_hash"], r["label"]), r)
            for r in await self.store.leaderboard(ctx.context_key(), limit=1000)
        ]
        me = self.store.person(hash_phone(ctx.sender))
        if name.lower() in ("me", "mine"):
            matches = [(label, r) for label, r in people if r["user_hash"] == me]
        else:
            wanted = name.strip(".").lower()
            # An old name still finds someone, unless another person has it now.
            matches = [
                (label, r) for label, r in people
                if label.strip(".").lower() == wanted
            ]
            if not matches and not (
                self.name_registry is not None and self.name_registry.is_taken(wanted)
            ):
                matches = [
                    (label, r) for label, r in people
                    if (r["label"] or "").strip(".").lower() == wanted
                ]
            if not matches:
                known = ", ".join(sorted({label for label, _ in people}))
                return CommandResult.error(
                    f"No predictions here from {name}."
                    + (f" There are some from: {known}." if known else "")
                )

        theirs = {h for _, r in matches for h in r["hashes"]}
        mine = not matches or me in {r["user_hash"] for _, r in matches}
        title = ("Your" if mine else f"{matches[0][0]}'s") + " open predictions"
        right = sum(r["right"] for _, r in matches)
        judged = right + sum(r["wrong"] for _, r in matches)
        if judged:
            title += f" ({right}/{judged} right so far)"
        return self._render(
            title, [p for p in open_here if p.user_hash in theirs], mine=mine,
        )

    def _render(
        self, title: str, rows: list, *, with_names: bool = False, mine: bool,
    ) -> CommandResult:
        if not rows:
            hint = (
                "\n  Make one with `!predict <claim> by <date>`." if mine else ""
            )
            return CommandResult.ok(f"{title}: (none){hint}")
        lines = [f"{title}:"]
        for p in rows[:self.MAX_ROWS]:
            who = ""
            if with_names:
                who = f" {live_label(self.name_registry, p.user_hash, p.user_label)}:"
            lines.append(
                f"  #{p.id}{who} {p.claim} "
                f"({_format_remaining(p.deadline_utc)}, "
                f"due {_format_deadline(p.deadline_utc)})"
            )
        if len(rows) > self.MAX_ROWS:
            lines.append(f"  …and {len(rows) - self.MAX_ROWS} due later.")
        return CommandResult.ok("\n".join(lines))


class ResolveCommand(BaseCommand):
    name = "resolve"
    aliases = ["verdict"]
    description = "Vote to mark a prediction right, wrong, or unclear."
    usage = "!resolve <id> right|wrong|unclear [reason]"
    help_explanation = (
        "Cast a resolution vote. Two distinct non-predictor users "
        "agreeing on the same verdict resolves the prediction; admins "
        "resolve solo. Predictors can't vote on their own. The cron "
        "auto-resolver also resolves predictions independently using "
        "live data + the bot's research tools."
    )

    def __init__(
        self,
        store: PredictionStore,
        name_registry=None,
        admin_numbers: Optional[list] = None,
    ):
        self.store = store
        self.name_registry = name_registry
        # Not a copy: SignalHandler adds admins' UUIDs to the shared list.
        self.admin_numbers = admin_numbers or []

    def _is_admin(self, sender: str) -> bool:
        return bool(sender) and sender in self.admin_numbers

    async def execute(self, ctx: CommandContext) -> CommandResult:
        if len(ctx.args) < 2:
            return CommandResult.error(
                "Usage: `!resolve <id> right|wrong|unclear [reason]`"
            )
        try:
            pred_id = int(ctx.args[0])
        except ValueError:
            return CommandResult.error(
                f"`{ctx.args[0]}` isn't a prediction id. Try `!predictions` to find one."
            )
        verdict = ctx.args[1].lower()
        if verdict not in VALID_VERDICTS:
            return CommandResult.error(
                f"Verdict must be one of: {', '.join(sorted(VALID_VERDICTS))}"
            )
        note = " ".join(ctx.args[2:]).strip() or None

        # Cheap pre-check so we can give a chat-aware "wrong chat" error
        # instead of a generic "not_found" from the vote path.
        pred = await self.store.get(pred_id)
        if pred is None:
            return CommandResult.error(f"No prediction #{pred_id}.")
        if pred.context_key != ctx.context_key():
            return CommandResult.error(
                f"#{pred_id} belongs to a different chat — resolve it there."
            )

        is_admin = self._is_admin(ctx.sender)
        result = await self.store.vote_to_resolve(
            pred_id,
            voter_user_hash=hash_phone(ctx.sender),
            verdict=verdict,
            note=note,
            is_admin=is_admin,
        )
        status = result.get("status")

        if status == "self_vote":
            return CommandResult.error(
                f"You can't vote on your own prediction. Wait for "
                f"{self.store.RESOLUTION_VOTE_THRESHOLD} other users to "
                f"agree, or for the auto-resolver to settle it at the "
                f"deadline."
            )
        if status == "not_pending":
            return CommandResult.error(
                f"#{pred_id} is already resolved or expired."
            )
        if status == "not_found":
            return CommandResult.error(f"No prediction #{pred_id}.")

        if status == "resolved":
            record = await self.store.user_record(
                pred.user_hash, pred.context_key,
            )
            record_str = ""
            if record["accuracy"] is not None:
                label = live_label(self.name_registry, pred.user_hash, pred.user_label)
                record_str = (
                    f"\n  {label}'s record: {record['right']}/"
                    f"{record['right'] + record['wrong']} "
                    f"({int(record['accuracy'] * 100)}%)"
                )
            emoji = VERDICT_EMOJI.get(verdict, "•")
            tag = (
                "(admin override)" if result.get("by_admin")
                else f"({result.get('agreeing_count', 0)}-user consensus)"
            )
            return CommandResult.ok(
                f"{emoji} #{pred_id} resolved *{verdict}* {tag}"
                f"{f' — {note}' if note else ''}\n"
                f"  Claim: {pred.claim}{record_str}"
            )

        if status == "voted":
            agreeing = result.get("agreeing_count", 1)
            needed = result.get("needed", self.store.RESOLUTION_VOTE_THRESHOLD)
            remaining = max(0, needed - agreeing)
            tally = result.get("dissenting_summary", "")
            tally_part = f" Tally: {tally}." if tally else ""
            return CommandResult.ok(
                f"Vote recorded for #{pred_id} → *{verdict}*. "
                f"{remaining} more {'agreement' if remaining == 1 else 'agreements'} "
                f"needed to apply.{tally_part}"
            )

        return CommandResult.error(f"Unexpected vote status: {status}")


class LeaderboardCommand(BaseCommand):
    name = "leaderboard"
    aliases = ["lb", "scores"]
    description = "Prediction accuracy ranking for this chat."
    usage = "!leaderboard"
    help_explanation = (
        "Ranks chat members by prediction accuracy, where a longer record "
        "beats one lucky guess: 9/10 ranks above 1/1. `unclear` and "
        "still-pending predictions don't count."
    )

    def __init__(self, store: PredictionStore, name_registry=None):
        self.store = store
        self.name_registry = name_registry

    async def execute(self, ctx: CommandContext) -> CommandResult:
        rows = await self.store.leaderboard(ctx.context_key(), limit=1000)
        scoring = [r for r in rows if (r["right"] + r["wrong"]) > 0]
        if not scoring and not any(r["pending"] for r in rows):
            return CommandResult.ok(
                "No predictions yet. Try `!predict AAPL above $200 by June 1`."
            )

        lines = ["⚖ Prediction leaderboard"]
        last_pct, out_of_order = 100, False
        for i, r in enumerate(scoring[:20], 1):
            judged = r["right"] + r["wrong"]
            pct = int(r["accuracy"] * 100)
            out_of_order |= pct > last_pct
            last_pct = pct
            label = live_label(self.name_registry, r["user_hash"], r["label"])
            lines.append(
                f"  {i}. {label:<14} {r['right']}/{judged} ({pct}%)"
            )
        if out_of_order:
            lines.append("  Longer records count for more.")
        pending_total = sum(r["pending"] for r in rows)
        if pending_total:
            lines.append(f"\n  {pending_total} still pending.")
        return CommandResult.ok("\n".join(lines))

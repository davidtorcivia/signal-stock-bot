"""
Paper-trading portfolio for Sigil.

Per-context ledger: each chat that enables the `portfolio` command gets
its own portfolio. The bot is the only trader; humans interact by tipping
cash into the pot (`!tip`) and watching the bot's positions and PnL.

Schema (sqlite, lives in the same db as predictions):
  portfolios   — one row per context_key. cash, starting_balance, label.
  positions    — long-only, fractional shares, average-cost lots.
  trades       — every fill, with reason + source ('cron'/'reactive'/'admin').
  tips         — every cash injection from a chat member, capped per ET day.

Design choices:
  - Cash is denormalized on `portfolios.cash` so status reads don't have
    to re-aggregate the entire trade history. All writes (buy/sell/tip)
    update cash atomically inside a transaction.
  - Positions use simple average-cost basis. Realized PnL on sells uses
    that average against the sell price; any remaining shares keep the
    same avg_cost.
  - Tip cap is $20/user/day in ET — same TZ boundary as the same-day
    prediction rule, for consistency.
  - V1 is long-only. `qty` is always > 0; sells reduce qty (deleting the
    row when it hits zero), they can't go short.

The execution layer (quote fetching, market-hours rejection) lives in
`paper_portfolio_executor.py`. This module is the persistence layer
only — it doesn't know what a Quote is.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import aiosqlite

from .database import db_session

logger = logging.getLogger(__name__)


# Day boundary for the per-user tip cap. Same TZ as the prediction
# same-day rule so the rules feel consistent to users.
_TIP_CAP_TZ = ZoneInfo("America/New_York")


# Marker embedded in context_key to scope a portfolio to a specific bot
# in a multi-bot group. Each bot in a chat thus has its own cash,
# positions, options, orders, trades, tips, and journal — battle bots
# can co-exist. Legacy single-bot context_keys (no marker) continue to
# work unchanged for back-compat; the migration in
# `migrate_portfolios_to_bot_scope` rewrites them on startup.
_BOT_SCOPE_DELIM = "@bot:"


def portfolio_context_key(context_key: str, bot_id: Optional[int]) -> str:
    """Combine a chat context_key with the responding bot's id so each
    bot gets its own portfolio. Returns the input unchanged when
    `bot_id` is None — that path is used by legacy single-bot tests
    that don't know about the multi-bot scoping.
    """
    if bot_id is None or not context_key:
        return context_key
    # Don't double-scope an already-scoped key. Defensive — callers
    # should pass the raw chat key but tests occasionally round-trip.
    if _BOT_SCOPE_DELIM in context_key:
        return context_key
    return f"{context_key}{_BOT_SCOPE_DELIM}{bot_id}"


def parse_portfolio_key(scoped_key: str) -> tuple[str, Optional[int]]:
    """Inverse of `portfolio_context_key`. Returns (chat_context_key,
    bot_id_or_none). For unscoped legacy keys returns (key, None).
    For malformed scoped keys (`@bot:` present but suffix isn't an int,
    or double-scoped) returns (chat_key, None) so downstream routing
    operates on the cleaned-up prefix rather than a corrupted full
    string."""
    if not scoped_key:
        # Coerce None / "" defensively — callers do `chat_key.startswith(...)`.
        return "", None
    if _BOT_SCOPE_DELIM not in scoped_key:
        return scoped_key, None
    chat_key, _, bot_part = scoped_key.rpartition(_BOT_SCOPE_DELIM)
    # Double-scope guard: a value like `group:X@bot:1@bot:2` would
    # rpartition cleanly to ("group:X@bot:1", 2), but the chat_key
    # still carries an embedded scope — that's never legitimate.
    # Treat as malformed and reject the bot_id.
    if _BOT_SCOPE_DELIM in chat_key:
        return chat_key, None
    try:
        bot_id = int(bot_part)
    except ValueError:
        # Malformed suffix — return the rpartition prefix (chat_key)
        # rather than the full scoped_key so downstream `startswith`
        # / send routing operates on the cleaned-up chat key. The
        # bot_id is None so callers fall back to policy/default.
        return chat_key, None
    # Reject negative bot_ids — autoincrement guarantees ids start at 1.
    if bot_id <= 0:
        return chat_key, None
    return chat_key, bot_id


SOURCE_CRON = "cron"
SOURCE_REACTIVE = "reactive"
SOURCE_ADMIN = "admin"
# Order-watcher driven trades. Distinct from `reactive` so admins /
# audits can tell at a glance which fills came from auto-fired
# conditional orders vs which came from a real chat conversation.
# Used both for the trigger fill itself and for any follow-up trades
# the bot makes inside the order-fired !ask reaction.
SOURCE_ORDER = "order"
# Auto-settlement of expired options contracts (ITM cash-settle or OTM
# expire-worthless). Distinguishes positions that closed via an
# explicit bot decision from those that ran to expiration.
SOURCE_SETTLEMENT = "settle"
VALID_SOURCES = {
    SOURCE_CRON, SOURCE_REACTIVE, SOURCE_ADMIN, SOURCE_ORDER,
    SOURCE_SETTLEMENT,
}


def _is_valid_amount(value: float) -> bool:
    """Reject NaN and infinities. Dollar/share inputs that aren't real
    finite numbers must never reach the SQL layer — NaN compares False
    against every threshold (so `<=0` checks pass), and Inf would burn
    the entire portfolio in one trade."""
    return math.isfinite(value)

SIDE_BUY = "buy"
SIDE_SELL = "sell"

# Which way an options position faces. Long pays premium and owns
# optionality; short collects premium and owes it.
LONG = "long"
SHORT = "short"

# Conditional-order kinds. `stop` triggers AGAINST the prevailing
# direction (buy on rise, sell on fall — protective + breakout). `limit`
# triggers WITH the direction (buy on dip, sell on rise — entry +
# take-profit). The four (side, kind) combinations and their
# trigger-relative-to-current-price predicates are encoded in
# `Order.should_fire`.
KIND_STOP = "stop"
KIND_LIMIT = "limit"
VALID_ORDER_KINDS = {KIND_STOP, KIND_LIMIT}

# Order lifecycle:
#   pending   →  in_flight  →  {filled, failed}
#   pending   →  cancelled                          (LLM/admin cancel)
#   pending   →  expired                            (past expires_at)
#
# `in_flight` is a short-lived claim state used by the watcher to
# guarantee at-most-once execution: claim_for_fill atomically moves
# pending → in_flight, the executor runs, then finalize_fill moves
# in_flight → filled (or → failed). If the process crashes between
# claim and finalize, the row stays `in_flight` and is NEVER re-fired
# by the next watcher tick — better to leak one stuck row (the trade
# is in the `trades` ledger regardless) than to double-fire and
# double-debit cash.
ORDER_PENDING = "pending"
ORDER_IN_FLIGHT = "in_flight"
ORDER_FILLED = "filled"
ORDER_CANCELLED = "cancelled"
ORDER_EXPIRED = "expired"
ORDER_FAILED = "failed"
VALID_ORDER_STATUSES = {
    ORDER_PENDING, ORDER_IN_FLIGHT, ORDER_FILLED, ORDER_CANCELLED,
    ORDER_EXPIRED, ORDER_FAILED,
}


@dataclass
class Portfolio:
    context_key: str
    cash: float
    starting_balance: float
    label: Optional[str]
    created_at: float


@dataclass
class Position:
    context_key: str
    ticker: str
    qty: float
    avg_cost: float


@dataclass
class OptionPosition:
    """An options position, long or short.

    `qty` is whole contracts and is always > 0; `side` carries the
    direction. `multiplier` is shares-per-contract — 100 for standard US
    equity options. `avg_premium` is per-share, so a long position's
    cost basis and a short position's credit are both
    qty × multiplier × avg_premium.

    `collateral` is dollars removed from cash when the short was opened
    and returned when it closes. Holding it out of cash rather than
    tracking a separate buying-power number means every existing cash
    check in this file already refuses to spend money that is pledged
    against a short. Long positions carry 0.
    """
    context_key: str
    contract_symbol: str   # canonical OCC, e.g. AAPL250620C00175000
    underlying: str
    option_type: str       # 'call' or 'put'
    strike: float
    expiration: float      # unix ts; midnight UTC of expiration date
    qty: float
    avg_premium: float
    multiplier: int
    side: str = LONG
    collateral: float = 0.0

    @property
    def is_short(self) -> bool:
        return self.side == SHORT

    def signed_qty(self) -> float:
        """Contracts, negative when short. For exposure arithmetic."""
        return -self.qty if self.is_short else self.qty


@dataclass
class OptionTrade:
    id: int
    context_key: str
    ts: float
    contract_symbol: str
    underlying: str
    option_type: str
    strike: float
    expiration: float
    side: str              # 'buy' / 'sell' / 'settle'
    qty: float
    premium: float         # per-share premium at fill (or intrinsic on settle)
    multiplier: int
    proceeds: float        # qty * premium * multiplier — always positive
    realized_pnl: Optional[float]
    reason: Optional[str]
    source: str


@dataclass
class Trade:
    id: int
    context_key: str
    ts: float
    ticker: str
    side: str
    qty: float
    price: float
    proceeds: float       # always positive; cash delta = +proceeds (sell) / -proceeds (buy)
    realized_pnl: Optional[float]
    reason: Optional[str]
    source: str


@dataclass
class Tip:
    id: int
    context_key: str
    ts: float
    tipper_user_hash: str
    tipper_label: Optional[str]
    amount: float
    note: Optional[str]


@dataclass
class Order:
    """Conditional order awaiting a price trigger.

    Exactly one of (`qty`, `dollars`, `close_position=True`) is set:
      - `qty`: exact share count (buy or sell) — or contract count for
        options orders
      - `dollars`: dollar amount (BUY ONLY — converted to qty at fill
        using the trigger-time quote). NOT supported for options.
      - `close_position`: SELL ONLY — fill against the entire current
        position at trigger time

    Options vs equity discrimination: `contract_symbol` is None for
    equity orders (where `ticker` is the security and `trigger_price`
    is the equity share price). For options orders, `contract_symbol`
    holds the OCC symbol, `ticker` holds the UNDERLYING (for grouping
    in admin/status views), and `trigger_price` is the per-share
    PREMIUM at which the order fires.
    """
    id: int
    context_key: str
    ticker: str
    side: str         # SIDE_BUY / SIDE_SELL
    kind: str         # KIND_STOP / KIND_LIMIT
    trigger_price: float
    qty: Optional[float]
    dollars: Optional[float]
    close_position: bool
    reason: Optional[str]
    status: str       # one of VALID_ORDER_STATUSES
    created_at: float
    expires_at: Optional[float]
    filled_at: Optional[float]
    fill_price: Optional[float]
    fill_qty: Optional[float]
    fill_note: Optional[str]   # error reason on status='failed'
    contract_symbol: Optional[str] = None  # None for equity orders

    def should_fire(self, current_price: float) -> bool:
        """True iff the trigger has been crossed by `current_price`.

        Direction depends on the (side, kind) pairing:
          - buy + stop  → fires when price >= trigger (breakout entry)
          - buy + limit → fires when price <= trigger (pullback entry)
          - sell + stop → fires when price <= trigger (stop-loss)
          - sell + limit → fires when price >= trigger (take-profit)
        """
        if self.side == SIDE_BUY and self.kind == KIND_STOP:
            return current_price >= self.trigger_price
        if self.side == SIDE_BUY and self.kind == KIND_LIMIT:
            return current_price <= self.trigger_price
        if self.side == SIDE_SELL and self.kind == KIND_STOP:
            return current_price <= self.trigger_price
        if self.side == SIDE_SELL and self.kind == KIND_LIMIT:
            return current_price >= self.trigger_price
        # Defensive default — any unknown pair won't fire. Validation
        # at insert time should make this branch unreachable.
        return False

    def trigger_direction(self) -> str:
        """'above' if the order fires when price rises to/past trigger,
        'below' if it fires when price falls to/past trigger. Used in
        human-readable summaries."""
        if (self.side == SIDE_BUY and self.kind == KIND_STOP) or (
            self.side == SIDE_SELL and self.kind == KIND_LIMIT
        ):
            return "above"
        return "below"


# ── Short-option collateral ────────────────────────────────────────────────
#
# Every short is either cash-secured, covered by stock, or defined by a
# protective long leg. Naked calls are rejected outright: their loss is
# unbounded, so no finite amount of collateral makes them safe, and a
# paper book that allows them stops teaching anything.
#
# Collateral is held OUT of cash rather than tracked as a separate
# buying-power figure. That way `buy`, `buy_option` and every other cash
# check in this file already refuse to spend money pledged to a short,
# with no changes to any of them.


def _short_collateral(
    option_type: str,
    strike: float,
    qty: float,
    multiplier: int,
    *,
    shares_held: float,
    protective_strike: Optional[float],
) -> tuple[float, Optional[str]]:
    """`(dollars_to_pledge, error)` for writing `qty` contracts.

    `protective_strike` is the strike of a long leg in the same
    underlying, type and expiry that caps the loss, or None.
    """
    notional = qty * multiplier
    if option_type == "put":
        if protective_strike is not None and protective_strike < strike:
            # Put credit spread: the most it can lose is the width.
            return (strike - protective_strike) * notional, None
        # Cash-secured: enough to buy the stock if assigned.
        return strike * notional, None

    if shares_held + 1e-9 >= notional:
        # Covered call. The shares are the collateral; sell() refuses to
        # let them go while the call is open.
        return 0.0, None
    if protective_strike is not None and protective_strike > strike:
        # Call credit spread: capped at the width.
        return (protective_strike - strike) * notional, None
    return 0.0, (
        "Naked calls aren't allowed: loss is unbounded. Either hold "
        f"{notional:g} shares of the underlying first (covered call) or "
        "buy a higher-strike call in the same expiry (credit spread)."
    )


# The single definition of "this short call is backed by stock".
#
# `collateral` does double duty: how much cash is pledged, and — by
# being zero — which backing a row uses. Four facts keep that
# equivalence true, and breaking any one of them puts an unbounded-loss
# position in the book:
#
#   1. write_option prices the WHOLE row on every write, never the
#      incoming tranche alone.
#   2. That price REPLACES the old pledge, downward as well as upward.
#   3. _short_collateral returns exactly 0.0 for the covered branch and
#      a strictly positive figure for both others.
#   4. close_short_option scales collateral LINEARLY with qty, which is
#      what lets 1-3 survive a partial close.
#
# Two consumers depend on the equivalence (the share reservation in
# sell() and the reserve subtraction in _short_context); they share this
# text so they cannot drift apart. tests/test_paper_portfolio_shorts.py
# asserts the invariant directly after every multi-leg sequence.
_SHARE_BACKED_CALLS_SQL = (
    "SELECT COALESCE(SUM(qty * multiplier), 0) FROM options_positions "
    "WHERE context_key = ? AND underlying = ? "
    "AND option_type = 'call' AND side = ? AND collateral <= 0"
)


def _structure_label(
    option_type: str,
    shares_held: float,
    protective_strike: Optional[float],
    multiplier: int,
    qty: float,
) -> str:
    """Name the structure a write creates, for the trade confirmation."""
    if option_type == "call":
        if shares_held + 1e-9 >= qty * multiplier:
            return "covered call"
        if protective_strike is not None:
            return "call credit spread"
        return "short call"
    if protective_strike is not None:
        return "put credit spread"
    return "cash-secured put"


def _et_day_bounds(now_ts: Optional[float] = None) -> tuple[float, float]:
    """[start_ts, end_ts) covering the current ET calendar day in unix
    seconds. Used to scope the per-user tip cap to one ET day."""
    now = dt.datetime.fromtimestamp(
        now_ts if now_ts is not None else time.time(), tz=_TIP_CAP_TZ,
    )
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + dt.timedelta(days=1)
    return start.timestamp(), end.timestamp()


class PortfolioStore:
    """SQLite-backed paper portfolio per context_key.

    All write methods take a `context_key` and operate inside the same
    transaction. Auto-creates a portfolio on first write with the
    configured seed balance.
    """

    INITIAL_SEED = 1000.0
    DAILY_TIP_CAP = 20.0  # per user, per ET calendar day

    def __init__(
        self,
        db_path: str,
        *,
        initial_seed: float = INITIAL_SEED,
        daily_tip_cap: float = DAILY_TIP_CAP,
    ):
        self.db_path = Path(db_path)
        self.initial_seed = float(initial_seed)
        self.daily_tip_cap = float(daily_tip_cap)
        self._initialized = False
        # Init lock — without it, two coroutines that race into the
        # first call both open separate sqlite connections, both run
        # CREATE TABLE statements, and SQLite's single-writer model
        # raises "database is locked". The boolean flag alone is
        # insufficient: it's not set until the entire init block
        # completes, leaving a race window long enough that a
        # parallel `await store.foo()` slips through. The lock
        # narrows that window to zero.
        import asyncio as _asyncio
        self._init_lock = _asyncio.Lock()

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            # Re-check inside the lock — another coroutine may have
            # finished init while we were waiting.
            if self._initialized:
                return
            await self._do_init()
            self._initialized = True

    async def _do_init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            from .database import apply_db_pragmas
            await apply_db_pragmas(db)
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolios (
                    context_key TEXT PRIMARY KEY,
                    cash REAL NOT NULL,
                    starting_balance REAL NOT NULL,
                    label TEXT,
                    created_at REAL NOT NULL,
                    bot_id INTEGER
                )
                """
            )
            cursor = await db.execute("PRAGMA table_info(portfolios)")
            cols = {r[1] for r in await cursor.fetchall()}
            if "bot_id" not in cols:
                await db.execute("ALTER TABLE portfolios ADD COLUMN bot_id INTEGER")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    context_key TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    qty REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    PRIMARY KEY (context_key, ticker)
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_key TEXT NOT NULL,
                    ts REAL NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty REAL NOT NULL,
                    price REAL NOT NULL,
                    proceeds REAL NOT NULL,
                    realized_pnl REAL,
                    reason TEXT,
                    source TEXT NOT NULL
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_context_ts "
                "ON trades(context_key, ts DESC)"
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS tips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_key TEXT NOT NULL,
                    ts REAL NOT NULL,
                    tipper_user_hash TEXT NOT NULL,
                    tipper_label TEXT,
                    amount REAL NOT NULL,
                    note TEXT
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tips_context_user_ts "
                "ON tips(context_key, tipper_user_hash, ts DESC)"
            )
            # Cron firing log — one row per (context_key, slot). The
            # trading worker checks this on every minute-tick to avoid
            # double-firing across bot restarts. Slots are stable
            # strings like 'open' / 'midday' / 'close'.
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_cron_runs (
                    context_key TEXT NOT NULL,
                    slot TEXT NOT NULL,
                    last_fired_ts REAL NOT NULL,
                    PRIMARY KEY (context_key, slot)
                )
                """
            )
            # Conditional orders. Exactly one of (qty, dollars,
            # close_position) is set per row. Watcher polls
            # status='pending' rows every ~5 min during market hours.
            # `contract_symbol` is NULL for equity orders (ticker is
            # the security) and the OCC contract for options orders
            # (ticker is the UNDERLYING; trigger_price is the per-share
            # option premium).
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_key TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    trigger_price REAL NOT NULL,
                    qty REAL,
                    dollars REAL,
                    close_position INTEGER NOT NULL DEFAULT 0,
                    reason TEXT,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    filled_at REAL,
                    fill_price REAL,
                    fill_qty REAL,
                    fill_note TEXT,
                    contract_symbol TEXT
                )
                """
            )
            # Migrate: add contract_symbol column if upgrading from a
            # schema that didn't have it. Match the bot_id migration
            # pattern in this file.
            cursor = await db.execute("PRAGMA table_info(portfolio_orders)")
            order_cols = {r[1] for r in await cursor.fetchall()}
            if "contract_symbol" not in order_cols:
                await db.execute(
                    "ALTER TABLE portfolio_orders ADD COLUMN contract_symbol TEXT"
                )
            # Hot path for the watcher: "give me all pending orders, in
            # arrival order". Status filter is selective (most rows go
            # filled/cancelled within their lifetime), so a partial
            # index is overkill — a plain (status, ticker) covering
            # index handles both the watcher scan and the per-context
            # status display.
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_orders_status_ticker "
                "ON portfolio_orders(status, ticker)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_orders_context_status "
                "ON portfolio_orders(context_key, status, created_at DESC)"
            )
            # Options positions. One row per (context_key,
            # contract_symbol) — a context is either long or short a
            # given contract, never both, so buying while short reduces
            # the short exactly as a real account nets. Contract symbol
            # is the canonical OCC form — see src/options_symbols.py for
            # parsing helpers. `expiration` is unix-ts at start-of-day
            # for the expiration date so settlement can compare with
            # ``time.time()`` directly.
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS options_positions (
                    context_key TEXT NOT NULL,
                    contract_symbol TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    option_type TEXT NOT NULL,
                    strike REAL NOT NULL,
                    expiration REAL NOT NULL,
                    qty REAL NOT NULL,
                    avg_premium REAL NOT NULL,
                    multiplier INTEGER NOT NULL DEFAULT 100,
                    side TEXT NOT NULL DEFAULT 'long',
                    collateral REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (context_key, contract_symbol)
                )
                """
            )
            # Migrate: rows written before shorts existed are all long
            # with nothing pledged, which is what the defaults say.
            cursor = await db.execute("PRAGMA table_info(options_positions)")
            opt_cols = {r[1] for r in await cursor.fetchall()}
            if "side" not in opt_cols:
                await db.execute(
                    "ALTER TABLE options_positions ADD COLUMN "
                    "side TEXT NOT NULL DEFAULT 'long'"
                )
            if "collateral" not in opt_cols:
                await db.execute(
                    "ALTER TABLE options_positions ADD COLUMN "
                    "collateral REAL NOT NULL DEFAULT 0"
                )
            # Speeds up the settlement worker's "what's expiring at or
            # before now?" scan across all contexts.
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_options_pos_expiration "
                "ON options_positions(expiration)"
            )
            # Options trade ledger. Mirrors `trades` but with the extra
            # contract metadata so a single SELECT carries everything
            # needed to display a fill without joining back to
            # options_positions (which may already be gone for closed
            # trades).
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS option_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_key TEXT NOT NULL,
                    ts REAL NOT NULL,
                    contract_symbol TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    option_type TEXT NOT NULL,
                    strike REAL NOT NULL,
                    expiration REAL NOT NULL,
                    side TEXT NOT NULL,
                    qty REAL NOT NULL,
                    premium REAL NOT NULL,
                    multiplier INTEGER NOT NULL DEFAULT 100,
                    proceeds REAL NOT NULL,
                    realized_pnl REAL,
                    reason TEXT,
                    source TEXT NOT NULL
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_option_trades_context_ts "
                "ON option_trades(context_key, ts DESC)"
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Portfolio lifecycle
    # ------------------------------------------------------------------

    async def ensure_portfolio(
        self,
        context_key: str,
        *,
        label: Optional[str] = None,
    ) -> Portfolio:
        """Create the portfolio for this context if it doesn't exist, or
        return the existing one. Idempotent — safe to call on every
        portfolio operation.

        Race-free: uses INSERT OR IGNORE so two concurrent first-time
        ensure_portfolio calls don't deadlock or crash with a UNIQUE
        violation. The follow-up SELECT picks up whichever row won.
        """
        await self._ensure_initialized()
        async with db_session(self) as db:
            await db.execute(
                """INSERT OR IGNORE INTO portfolios
                   (context_key, cash, starting_balance, label, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    context_key, self.initial_seed, self.initial_seed,
                    label, time.time(),
                ),
            )
            await db.commit()
            cursor = await db.execute(
                "SELECT context_key, cash, starting_balance, label, created_at "
                "FROM portfolios WHERE context_key = ?",
                (context_key,),
            )
            row = await cursor.fetchone()
        # Row is guaranteed to exist after the upsert above.
        assert row is not None
        return Portfolio(
            context_key=row[0], cash=row[1], starting_balance=row[2],
            label=row[3], created_at=row[4],
        )

    async def reset(self, context_key: str) -> bool:
        """Wipe the portfolio: drop all positions, orders, trades, tips,
        cron-runs; re-seed cash to the initial seed. Returns True if a
        portfolio actually existed (and was reset).

        Admin-only — exposed via the dashboard. Not callable from chat
        because resetting under your own user would be a leaderboard cheat.
        """
        await self._ensure_initialized()
        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "SELECT 1 FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                exists = await cursor.fetchone()
                if not exists:
                    await db.rollback()
                    return False
                for table in (
                    "positions", "trades", "tips", "portfolio_cron_runs",
                    "portfolio_orders", "options_positions", "option_trades",
                ):
                    await db.execute(
                        f"DELETE FROM {table} WHERE context_key = ?",
                        (context_key,),
                    )
                await db.execute(
                    "UPDATE portfolios SET cash = ?, starting_balance = ? "
                    "WHERE context_key = ?",
                    (self.initial_seed, self.initial_seed, context_key),
                )
                await db.commit()
                return True
            except Exception:
                await db.rollback()
                raise

    async def get_portfolio(self, context_key: str) -> Optional[Portfolio]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT context_key, cash, starting_balance, label, created_at "
                "FROM portfolios WHERE context_key = ?",
                (context_key,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return Portfolio(
            context_key=row[0], cash=row[1], starting_balance=row[2],
            label=row[3], created_at=row[4],
        )

    async def positions(self, context_key: str) -> list[Position]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT context_key, ticker, qty, avg_cost "
                "FROM positions WHERE context_key = ? ORDER BY ticker",
                (context_key,),
            )
            rows = await cursor.fetchall()
        return [
            Position(context_key=r[0], ticker=r[1], qty=r[2], avg_cost=r[3])
            for r in rows
        ]

    async def get_position(
        self, context_key: str, ticker: str,
    ) -> Optional[Position]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT context_key, ticker, qty, avg_cost "
                "FROM positions WHERE context_key = ? AND ticker = ?",
                (context_key, ticker.upper()),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return Position(context_key=row[0], ticker=row[1], qty=row[2], avg_cost=row[3])

    # ------------------------------------------------------------------
    # Trading
    # ------------------------------------------------------------------

    async def buy(
        self,
        context_key: str,
        ticker: str,
        qty: float,
        price: float,
        *,
        reason: Optional[str] = None,
        source: str = SOURCE_REACTIVE,
    ) -> dict:
        """Execute a paper-money buy. Atomically: deducts cash, inserts
        trade row, upserts position with rolling average cost.

        Returns:
          {"ok": True, "trade_id": int, "cash_after": float,
           "qty_after": float, "avg_cost_after": float, "proceeds": float}
        or
          {"ok": False, "error": "<reason>"}
        """
        if source not in VALID_SOURCES:
            raise ValueError(f"invalid source: {source!r}")
        if not _is_valid_amount(qty) or not _is_valid_amount(price):
            return {"ok": False, "error": "Quantity and price must be finite numbers."}
        if qty <= 0:
            return {"ok": False, "error": "Quantity must be positive."}
        if price <= 0:
            return {"ok": False, "error": "Price must be positive."}
        ticker = ticker.upper().strip()
        if not ticker:
            return {"ok": False, "error": "Ticker required."}

        proceeds = qty * price
        await self.ensure_portfolio(context_key)

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                if row is None:
                    await db.rollback()
                    return {"ok": False, "error": "Portfolio not found."}
                cash = row[0]
                if proceeds > cash + 1e-9:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Insufficient cash: need ${proceeds:,.2f}, "
                            f"have ${cash:,.2f}."
                        ),
                    }

                # Update position with rolling average cost
                cursor = await db.execute(
                    "SELECT qty, avg_cost FROM positions "
                    "WHERE context_key = ? AND ticker = ?",
                    (context_key, ticker),
                )
                pos_row = await cursor.fetchone()
                if pos_row is None:
                    new_qty = qty
                    new_avg = price
                    await db.execute(
                        "INSERT INTO positions (context_key, ticker, qty, avg_cost) "
                        "VALUES (?, ?, ?, ?)",
                        (context_key, ticker, new_qty, new_avg),
                    )
                else:
                    old_qty, old_avg = pos_row[0], pos_row[1]
                    new_qty = old_qty + qty
                    new_avg = ((old_qty * old_avg) + (qty * price)) / new_qty
                    await db.execute(
                        "UPDATE positions SET qty = ?, avg_cost = ? "
                        "WHERE context_key = ? AND ticker = ?",
                        (new_qty, new_avg, context_key, ticker),
                    )

                # Deduct cash
                cash_after = cash - proceeds
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )

                # Record trade
                cursor = await db.execute(
                    """INSERT INTO trades
                       (context_key, ts, ticker, side, qty, price, proceeds,
                        realized_pnl, reason, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (
                        context_key, time.time(), ticker, SIDE_BUY,
                        qty, price, proceeds, reason, source,
                    ),
                )
                trade_id = cursor.lastrowid or 0
                await db.commit()
                return {
                    "ok": True,
                    "trade_id": trade_id,
                    "cash_after": cash_after,
                    "qty_after": new_qty,
                    "avg_cost_after": new_avg,
                    "proceeds": proceeds,
                }
            except Exception:
                await db.rollback()
                raise

    async def sell(
        self,
        context_key: str,
        ticker: str,
        qty: float,
        price: float,
        *,
        reason: Optional[str] = None,
        source: str = SOURCE_REACTIVE,
    ) -> dict:
        """Execute a paper-money sell. Atomically: credits cash, inserts
        trade row with realized_pnl, decrements position (deleting the
        row if qty hits zero).

        Returns:
          {"ok": True, "trade_id": int, "cash_after": float,
           "qty_after": float, "realized_pnl": float, "proceeds": float}
        or
          {"ok": False, "error": "<reason>"}

        V1 is long-only — selling more than you hold is rejected, not
        opened as a short.
        """
        if source not in VALID_SOURCES:
            raise ValueError(f"invalid source: {source!r}")
        if not _is_valid_amount(qty) or not _is_valid_amount(price):
            return {"ok": False, "error": "Quantity and price must be finite numbers."}
        if qty <= 0:
            return {"ok": False, "error": "Quantity must be positive."}
        if price <= 0:
            return {"ok": False, "error": "Price must be positive."}
        ticker = ticker.upper().strip()
        if not ticker:
            return {"ok": False, "error": "Ticker required."}

        await self.ensure_portfolio(context_key)
        proceeds = qty * price

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "SELECT qty, avg_cost FROM positions "
                    "WHERE context_key = ? AND ticker = ?",
                    (context_key, ticker),
                )
                pos_row = await cursor.fetchone()
                if pos_row is None:
                    await db.rollback()
                    return {"ok": False, "error": f"No position in {ticker}."}
                old_qty, old_avg = pos_row[0], pos_row[1]
                # Treat tiny float drift as full-close — caller asking to
                # sell "all" rounds against the stored qty.
                if qty > old_qty + 1e-6:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Only hold {old_qty:g} {ticker}; can't sell "
                            f"{qty:g}."
                        ),
                    }
                # Shares backing a covered call are spoken for. Selling
                # them would silently convert that call into a naked one,
                # which write_option refuses to open in the first place.
                cursor = await db.execute(
                    _SHARE_BACKED_CALLS_SQL, (context_key, ticker, SHORT),
                )
                reserved_row = await cursor.fetchone()
                reserved = float(reserved_row[0]) if reserved_row else 0.0
                if reserved > 0 and old_qty - qty < reserved - 1e-6:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"{reserved:g} {ticker} shares are covering "
                            f"short calls. Sell at most "
                            f"{max(0.0, old_qty - reserved):g}, or buy the "
                            f"calls back first with portfolio_close_option."
                        ),
                    }
                # Snap exact-close requests to the stored qty so the row
                # cleanly deletes instead of leaving a 1e-12 stub.
                if abs(qty - old_qty) < 1e-6:
                    qty = old_qty
                    proceeds = qty * price
                realized = (price - old_avg) * qty
                new_qty = old_qty - qty

                if new_qty <= 1e-9:
                    await db.execute(
                        "DELETE FROM positions WHERE context_key = ? AND ticker = ?",
                        (context_key, ticker),
                    )
                else:
                    # avg_cost stays the same on a partial sell — we're
                    # consuming shares with the existing average basis.
                    await db.execute(
                        "UPDATE positions SET qty = ? "
                        "WHERE context_key = ? AND ticker = ?",
                        (new_qty, context_key, ticker),
                    )

                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                cash = row[0] if row else 0.0
                cash_after = cash + proceeds
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )

                cursor = await db.execute(
                    """INSERT INTO trades
                       (context_key, ts, ticker, side, qty, price, proceeds,
                        realized_pnl, reason, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        context_key, time.time(), ticker, SIDE_SELL,
                        qty, price, proceeds, realized, reason, source,
                    ),
                )
                trade_id = cursor.lastrowid or 0
                await db.commit()
                return {
                    "ok": True,
                    "trade_id": trade_id,
                    "cash_after": cash_after,
                    "qty_after": new_qty if new_qty > 1e-9 else 0.0,
                    "realized_pnl": realized,
                    "proceeds": proceeds,
                }
            except Exception:
                await db.rollback()
                raise

    async def list_trades(
        self, context_key: str, *, limit: int = 20,
    ) -> list[Trade]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT id, context_key, ts, ticker, side, qty, price,
                          proceeds, realized_pnl, reason, source
                   FROM trades WHERE context_key = ?
                   ORDER BY ts DESC LIMIT ?""",
                (context_key, limit),
            )
            rows = await cursor.fetchall()
        return [
            Trade(
                id=r[0], context_key=r[1], ts=r[2], ticker=r[3],
                side=r[4], qty=r[5], price=r[6], proceeds=r[7],
                realized_pnl=r[8], reason=r[9], source=r[10],
            ) for r in rows
        ]

    async def realized_pnl_total(self, context_key: str) -> float:
        """Sum of realized PnL across all sell trades (equities +
        options closes + option settlements)."""
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) FROM trades "
                "WHERE context_key = ? AND side = 'sell'",
                (context_key,),
            )
            row = await cursor.fetchone()
            equity_realized = float(row[0]) if row else 0.0
            cursor = await db.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) FROM option_trades "
                "WHERE context_key = ? AND realized_pnl IS NOT NULL",
                (context_key,),
            )
            row = await cursor.fetchone()
            options_realized = float(row[0]) if row else 0.0
        return equity_realized + options_realized

    # ------------------------------------------------------------------

    # Options trading (long and short; multiplier 100 by default)
    # ------------------------------------------------------------------

    async def options_positions(self, context_key: str) -> list[OptionPosition]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT context_key, contract_symbol, underlying, option_type,
                          strike, expiration, qty, avg_premium, multiplier,
                          side, collateral
                   FROM options_positions
                   WHERE context_key = ? ORDER BY expiration, contract_symbol""",
                (context_key,),
            )
            rows = await cursor.fetchall()
        return [
            OptionPosition(
                context_key=r[0], contract_symbol=r[1], underlying=r[2],
                option_type=r[3], strike=float(r[4]), expiration=float(r[5]),
                qty=float(r[6]), avg_premium=float(r[7]), multiplier=int(r[8]),
                side=r[9] or LONG, collateral=float(r[10] or 0.0),
            ) for r in rows
        ]

    async def get_option_position(
        self, context_key: str, contract_symbol: str,
    ) -> Optional[OptionPosition]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT context_key, contract_symbol, underlying, option_type,
                          strike, expiration, qty, avg_premium, multiplier,
                          side, collateral
                   FROM options_positions
                   WHERE context_key = ? AND contract_symbol = ?""",
                (context_key, contract_symbol.upper()),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return OptionPosition(
            context_key=row[0], contract_symbol=row[1], underlying=row[2],
            option_type=row[3], strike=float(row[4]), expiration=float(row[5]),
            qty=float(row[6]), avg_premium=float(row[7]),
            multiplier=int(row[8]),
            side=row[9] or LONG, collateral=float(row[10] or 0.0),
        )

    async def list_options_positions_all(self) -> list[OptionPosition]:
        """Every open options position across every context — used by
        admin tooling and debug paths. The settlement worker should
        prefer `list_options_positions_due` which uses the
        `idx_options_pos_expiration` index to filter in SQL."""
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT context_key, contract_symbol, underlying, option_type,
                          strike, expiration, qty, avg_premium, multiplier,
                          side, collateral
                   FROM options_positions ORDER BY expiration"""
            )
            rows = await cursor.fetchall()
        return [
            OptionPosition(
                context_key=r[0], contract_symbol=r[1], underlying=r[2],
                option_type=r[3], strike=float(r[4]), expiration=float(r[5]),
                qty=float(r[6]), avg_premium=float(r[7]), multiplier=int(r[8]),
                side=r[9] or LONG, collateral=float(r[10] or 0.0),
            ) for r in rows
        ]

    async def list_options_positions_due(
        self, now_ts: float,
    ) -> list[OptionPosition]:
        """Open options positions whose expiration is at or before
        `now_ts`. Used by the settlement worker as the hot path —
        leverages `idx_options_pos_expiration` so this stays O(due)
        even when the table accumulates many future-dated positions.
        """
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT context_key, contract_symbol, underlying, option_type,
                          strike, expiration, qty, avg_premium, multiplier,
                          side, collateral
                   FROM options_positions
                   WHERE expiration <= ?
                   ORDER BY expiration, side DESC""",
                (float(now_ts),),
            )
            rows = await cursor.fetchall()
        return [
            OptionPosition(
                context_key=r[0], contract_symbol=r[1], underlying=r[2],
                option_type=r[3], strike=float(r[4]), expiration=float(r[5]),
                qty=float(r[6]), avg_premium=float(r[7]), multiplier=int(r[8]),
                side=r[9] or LONG, collateral=float(r[10] or 0.0),
            ) for r in rows
        ]

    async def buy_option(
        self,
        context_key: str,
        *,
        contract_symbol: str,
        underlying: str,
        option_type: str,
        strike: float,
        expiration: float,
        qty: float,
        premium: float,
        multiplier: int = 100,
        reason: Optional[str] = None,
        source: str = SOURCE_REACTIVE,
    ) -> dict:
        """Open or add to a long options position. Atomically deducts
        cost (qty × multiplier × premium) from cash, inserts an option
        trade, upserts the position with rolling avg_premium.

        Returns ``{"ok": True, "trade_id", "cash_after", "qty_after",
        "avg_premium_after", "proceeds"}`` on success, or
        ``{"ok": False, "error": str}`` otherwise.
        """
        if source not in VALID_SOURCES:
            raise ValueError(f"invalid source: {source!r}")
        if option_type not in ("call", "put"):
            return {"ok": False, "error": f"option_type must be 'call' or 'put', got {option_type!r}"}
        if not _is_valid_amount(qty) or not _is_valid_amount(premium):
            return {"ok": False, "error": "qty and premium must be finite numbers."}
        if qty <= 0:
            return {"ok": False, "error": "qty must be positive."}
        if premium <= 0:
            return {"ok": False, "error": "premium must be positive (no zero-bid opens)."}
        if multiplier <= 0:
            return {"ok": False, "error": "multiplier must be positive."}
        if strike <= 0:
            return {"ok": False, "error": "strike must be positive."}
        contract_symbol = contract_symbol.strip().upper()
        underlying = underlying.strip().upper()
        if not contract_symbol or not underlying:
            return {"ok": False, "error": "contract_symbol and underlying are required."}

        proceeds = qty * premium * multiplier
        await self.ensure_portfolio(context_key)

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                if row is None:
                    await db.rollback()
                    return {"ok": False, "error": "Portfolio not found."}
                cash = row[0]
                if proceeds > cash + 1e-9:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Insufficient cash: need ${proceeds:,.2f} "
                            f"(qty {qty:g} × premium ${premium:.2f} × "
                            f"{multiplier}), have ${cash:,.2f}."
                        ),
                    }

                cursor = await db.execute(
                    "SELECT qty, avg_premium, side FROM options_positions "
                    "WHERE context_key = ? AND contract_symbol = ?",
                    (context_key, contract_symbol),
                )
                pos_row = await cursor.fetchone()
                if pos_row is not None and (pos_row[2] or LONG) == SHORT:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Short {pos_row[0]:g} {contract_symbol}. Use "
                            f"portfolio_close_option to buy it back."
                        ),
                    }
                if pos_row is None:
                    new_qty = qty
                    new_avg = premium
                    await db.execute(
                        """INSERT INTO options_positions
                           (context_key, contract_symbol, underlying, option_type,
                            strike, expiration, qty, avg_premium, multiplier)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            context_key, contract_symbol, underlying, option_type,
                            float(strike), float(expiration), new_qty, new_avg,
                            int(multiplier),
                        ),
                    )
                else:
                    old_qty, old_avg = pos_row[0], pos_row[1]
                    new_qty = old_qty + qty
                    new_avg = ((old_qty * old_avg) + (qty * premium)) / new_qty
                    await db.execute(
                        "UPDATE options_positions SET qty = ?, avg_premium = ? "
                        "WHERE context_key = ? AND contract_symbol = ?",
                        (new_qty, new_avg, context_key, contract_symbol),
                    )

                cash_after = cash - proceeds
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )

                cursor = await db.execute(
                    """INSERT INTO option_trades
                       (context_key, ts, contract_symbol, underlying, option_type,
                        strike, expiration, side, qty, premium, multiplier,
                        proceeds, realized_pnl, reason, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (
                        context_key, time.time(), contract_symbol, underlying,
                        option_type, float(strike), float(expiration),
                        SIDE_BUY, qty, premium, int(multiplier), proceeds,
                        reason, source,
                    ),
                )
                trade_id = cursor.lastrowid or 0
                await db.commit()
                return {
                    "ok": True,
                    "trade_id": trade_id,
                    "cash_after": cash_after,
                    "qty_after": new_qty,
                    "avg_premium_after": new_avg,
                    "proceeds": proceeds,
                }
            except Exception:
                await db.rollback()
                raise

    async def _short_context(
        self, db, context_key: str, underlying: str, option_type: str,
        expiration: float, contract_symbol: str, add_qty: float,
    ) -> tuple[float, Optional[float], Optional[str]]:
        """`(shares_held, protective_strike, error)` for a prospective write.

        The protective leg must be big enough to cover every short in
        the same underlying/type/expiry once this one is added, so one
        long call can't be counted as the cap for two separate spreads.
        """
        cursor = await db.execute(
            "SELECT qty FROM positions WHERE context_key = ? AND ticker = ?",
            (context_key, underlying),
        )
        row = await cursor.fetchone()
        shares_held = float(row[0]) if row else 0.0
        # Shares already covering a short call are spent. Without this,
        # writing one contract at a time against the same 100 shares
        # reports "covered call" every time and pledges nothing — three
        # writes give three naked calls. Counts every expiry.
        #
        # This contract's own row is excluded because the caller re-prices
        # the whole row, existing contracts included, rather than pricing
        # each tranche on its own.
        cursor = await db.execute(
            _SHARE_BACKED_CALLS_SQL + " AND contract_symbol != ?",
            (context_key, underlying, SHORT, contract_symbol),
        )
        reserved_row = await cursor.fetchone()
        shares_held = max(
            0.0, shares_held - (float(reserved_row[0]) if reserved_row else 0.0)
        )

        cursor = await db.execute(
            """SELECT contract_symbol, strike, qty, side FROM options_positions
               WHERE context_key = ? AND underlying = ? AND option_type = ?
                 AND expiration = ?""",
            (context_key, underlying, option_type, float(expiration)),
        )
        legs = await cursor.fetchall()

        short_qty = add_qty + sum(
            float(q) for sym, _k, q, side in legs
            if side == SHORT and sym != contract_symbol
        )
        existing = next(
            (float(q) for sym, _k, q, side in legs
             if side == SHORT and sym == contract_symbol), 0.0,
        )
        short_qty += existing

        longs = [
            (float(k), float(q)) for _sym, k, q, side in legs
            if side == LONG and float(q) + 1e-9 >= short_qty
        ]
        return shares_held, longs, None

    async def write_option(
        self,
        context_key: str,
        *,
        contract_symbol: str,
        underlying: str,
        option_type: str,
        strike: float,
        expiration: float,
        qty: float,
        premium: float,
        multiplier: int = 100,
        reason: Optional[str] = None,
        source: str = SOURCE_REACTIVE,
    ) -> dict:
        """Sell to open: write `qty` contracts and collect the premium.

        Credits the premium to cash and pledges collateral against the
        obligation in the same transaction — see `_short_collateral` for
        which of cash-secured, covered, or spread applies. A write that
        would be a naked call is refused.
        """
        if source not in VALID_SOURCES:
            raise ValueError(f"invalid source: {source!r}")
        if option_type not in ("call", "put"):
            return {"ok": False, "error": f"option_type must be 'call' or 'put', got {option_type!r}"}
        if not _is_valid_amount(qty) or not _is_valid_amount(premium):
            return {"ok": False, "error": "qty and premium must be finite numbers."}
        if qty <= 0:
            return {"ok": False, "error": "qty must be positive."}
        if premium <= 0:
            return {"ok": False, "error": "premium must be positive (no zero-bid writes)."}
        if multiplier <= 0:
            return {"ok": False, "error": "multiplier must be positive."}
        if strike <= 0:
            return {"ok": False, "error": "strike must be positive."}
        contract_symbol = contract_symbol.strip().upper()
        underlying = underlying.strip().upper()
        if not contract_symbol or not underlying:
            return {"ok": False, "error": "contract_symbol and underlying are required."}

        proceeds = qty * premium * multiplier
        await self.ensure_portfolio(context_key)

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    """SELECT qty, avg_premium, side, collateral
                       FROM options_positions
                       WHERE context_key = ? AND contract_symbol = ?""",
                    (context_key, contract_symbol),
                )
                pos_row = await cursor.fetchone()
                if pos_row is not None and (pos_row[2] or LONG) == LONG:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Already long {pos_row[0]:g} {contract_symbol}. "
                            f"Close that with portfolio_sell_option before "
                            f"writing the same contract short."
                        ),
                    }

                shares_held, long_legs, err = await self._short_context(
                    db, context_key, underlying, option_type,
                    float(expiration), contract_symbol, qty,
                )
                if err:
                    await db.rollback()
                    return {"ok": False, "error": err}

                # Cheapest valid cap: for a short call the lowest long
                # strike above it, for a short put the highest below.
                if option_type == "call":
                    candidates = [k for k, _q in long_legs if k > strike]
                    protective = min(candidates) if candidates else None
                else:
                    candidates = [k for k, _q in long_legs if k < strike]
                    protective = max(candidates) if candidates else None

                # Price the ROW, not this tranche. Pricing tranches
                # separately lets one row mix bases — a first contract
                # covered by stock and a second capped by a leg — and
                # then `collateral > 0` stops describing the whole row:
                # the reservation check frees the shares while a
                # contract is still relying on them, leaving the row
                # short by a full width.
                existing_qty = float(pos_row[0]) if pos_row is not None else 0.0
                old_collateral = float(pos_row[3] or 0.0) if pos_row is not None else 0.0
                total_needed, err = _short_collateral(
                    option_type, float(strike), existing_qty + qty,
                    int(multiplier),
                    shares_held=shares_held, protective_strike=protective,
                )
                if err:
                    await db.rollback()
                    return {"ok": False, "error": err}
                # The re-price IS the row's price, so it replaces the old
                # pledge outright — including downward. Clamping it to
                # never refund looks conservative and is the opposite: a
                # row whose honest price falls to zero is one backed by
                # stock, and leaving a pledge on it puts it outside the
                # `collateral <= 0` bucket that both the share
                # reservation in sell() and the reserve subtraction in
                # _short_context use to find stock-backed rows. The
                # shares then walk out from under it.
                #
                # Refunding is safe because every input here already
                # excludes what other rows have claimed: `shares_held`
                # nets off every other stock-backed short, sell() will
                # not release shares a zero-collateral row is using, and
                # _protective_obligation will not release a leg a
                # pledged row depends on.
                new_collateral = total_needed
                collateral = new_collateral - old_collateral

                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                if row is None:
                    await db.rollback()
                    return {"ok": False, "error": "Portfolio not found."}
                cash = row[0]
                # The premium lands before the collateral is pledged, so
                # it counts toward covering it — same as a real
                # cash-secured write.
                if collateral > 0 and collateral > cash + proceeds + 1e-9:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Insufficient collateral: writing {qty:g} "
                            f"{contract_symbol} pledges ${collateral:,.2f}; "
                            f"have ${cash:,.2f} cash plus ${proceeds:,.2f} "
                            f"premium."
                        ),
                    }

                if pos_row is None:
                    new_qty, new_avg = qty, premium
                    await db.execute(
                        """INSERT INTO options_positions
                           (context_key, contract_symbol, underlying, option_type,
                            strike, expiration, qty, avg_premium, multiplier,
                            side, collateral)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            context_key, contract_symbol, underlying, option_type,
                            float(strike), float(expiration), new_qty, new_avg,
                            int(multiplier), SHORT, new_collateral,
                        ),
                    )
                else:
                    old_qty, old_avg = pos_row[0], pos_row[1]
                    new_qty = old_qty + qty
                    new_avg = ((old_qty * old_avg) + (qty * premium)) / new_qty
                    await db.execute(
                        "UPDATE options_positions SET qty = ?, avg_premium = ?, "
                        "collateral = ? "
                        "WHERE context_key = ? AND contract_symbol = ?",
                        (new_qty, new_avg, new_collateral, context_key, contract_symbol),
                    )

                cash_after = cash + proceeds - collateral
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )

                cursor = await db.execute(
                    """INSERT INTO option_trades
                       (context_key, ts, contract_symbol, underlying, option_type,
                        strike, expiration, side, qty, premium, multiplier,
                        proceeds, realized_pnl, reason, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (
                        context_key, time.time(), contract_symbol, underlying,
                        option_type, float(strike), float(expiration),
                        SIDE_SELL, qty, premium, int(multiplier), proceeds,
                        reason, source,
                    ),
                )
                trade_id = cursor.lastrowid or 0
                await db.commit()
                return {
                    "ok": True,
                    "trade_id": trade_id,
                    "cash_after": cash_after,
                    "qty_after": new_qty,
                    "avg_premium_after": new_avg,
                    "proceeds": proceeds,
                    "collateral": collateral,
                    "collateral_total": new_collateral,
                    # Labelled off the same total the pledge was priced
                    # on, so a row that outgrew its share cover reports
                    # the spread it actually became.
                    "structure": _structure_label(
                        option_type, shares_held, protective, int(multiplier),
                        existing_qty + qty,
                    ),
                }
            except Exception:
                await db.rollback()
                raise

    async def close_short_option(
        self,
        context_key: str,
        *,
        contract_symbol: str,
        qty: float,
        premium: float,
        reason: Optional[str] = None,
        source: str = SOURCE_REACTIVE,
        settlement_intrinsic: Optional[float] = None,
    ) -> dict:
        """Buy to close (some of) a short position at `premium`.

        Pays the cost, returns the pro-rata share of pledged collateral,
        and books realized PnL as (credit received - cost to close).

        `settlement_intrinsic` marks the expiry path: the trade is
        recorded as 'settle' and `premium` is per-share intrinsic. A
        short that expires worthless settles at 0 and simply hands the
        collateral back.
        """
        if source not in VALID_SOURCES:
            raise ValueError(f"invalid source: {source!r}")
        if not _is_valid_amount(qty) or qty <= 0:
            return {"ok": False, "error": "qty must be positive and finite."}
        if not _is_valid_amount(premium) or premium < 0:
            return {"ok": False, "error": "premium must be finite and non-negative."}
        contract_symbol = contract_symbol.strip().upper()
        if not contract_symbol:
            return {"ok": False, "error": "contract_symbol required."}

        await self.ensure_portfolio(context_key)
        is_settlement = settlement_intrinsic is not None
        side = "settle" if is_settlement else SIDE_BUY

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    """SELECT qty, avg_premium, underlying, option_type,
                              strike, expiration, multiplier, side, collateral
                       FROM options_positions
                       WHERE context_key = ? AND contract_symbol = ?""",
                    (context_key, contract_symbol),
                )
                pos_row = await cursor.fetchone()
                if pos_row is None:
                    await db.rollback()
                    return {"ok": False, "error": f"No options position in {contract_symbol}."}
                if (pos_row[7] or LONG) != SHORT:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"{contract_symbol} is a long position. Use "
                            f"portfolio_sell_option to close it."
                        ),
                    }
                old_qty, old_avg = pos_row[0], pos_row[1]
                underlying, option_type = pos_row[2], pos_row[3]
                strike, expiration = float(pos_row[4]), float(pos_row[5])
                multiplier = int(pos_row[6])
                old_collateral = float(pos_row[8] or 0.0)
                if qty > old_qty + 1e-6:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Only short {old_qty:g} contracts of "
                            f"{contract_symbol}; can't close {qty:g}."
                        ),
                    }
                if abs(qty - old_qty) < 1e-6:
                    qty = old_qty

                cost = qty * premium * multiplier
                # Short PnL is the mirror of long: the credit collected
                # minus what it costs to buy back.
                realized = (old_avg - premium) * qty * multiplier
                new_qty = old_qty - qty
                if new_qty <= 1e-9:
                    released = old_collateral
                    new_collateral = 0.0
                    await db.execute(
                        "DELETE FROM options_positions "
                        "WHERE context_key = ? AND contract_symbol = ?",
                        (context_key, contract_symbol),
                    )
                else:
                    released = old_collateral * (qty / old_qty)
                    new_collateral = old_collateral - released
                    await db.execute(
                        "UPDATE options_positions SET qty = ?, collateral = ? "
                        "WHERE context_key = ? AND contract_symbol = ?",
                        (new_qty, new_collateral, context_key, contract_symbol),
                    )

                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                cash = row[0] if row else 0.0
                # Settlement is not optional, so it is allowed to run the
                # book negative; a discretionary buy-to-close is not.
                if not is_settlement and cost > cash + released + 1e-9:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Insufficient cash to close: costs "
                            f"${cost:,.2f}, have ${cash:,.2f} plus "
                            f"${released:,.2f} released collateral."
                        ),
                    }
                cash_after = cash - cost + released
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )

                cursor = await db.execute(
                    """INSERT INTO option_trades
                       (context_key, ts, contract_symbol, underlying, option_type,
                        strike, expiration, side, qty, premium, multiplier,
                        proceeds, realized_pnl, reason, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        context_key, time.time(), contract_symbol, underlying,
                        option_type, strike, expiration,
                        side, qty, premium, multiplier, cost,
                        realized, reason, source,
                    ),
                )
                trade_id = cursor.lastrowid or 0
                await db.commit()
                return {
                    "ok": True,
                    "trade_id": trade_id,
                    "cash_after": cash_after,
                    "qty_after": new_qty if new_qty > 1e-9 else 0.0,
                    "realized_pnl": realized,
                    "cost": cost,
                    "collateral_released": released,
                    "underlying": underlying,
                    "option_type": option_type,
                    "strike": strike,
                    "expiration": expiration,
                    "multiplier": multiplier,
                }
            except Exception:
                await db.rollback()
                raise

    async def _protective_obligation(
        self, db, context_key: str, underlying: str, option_type: str,
        expiration: float, strike: float, multiplier: int,
    ) -> float:
        """Contracts of this long leg that shorts are relying on.

        A short is relying on a leg when the leg caps its loss — a
        higher-strike call above a short call, a lower-strike put below
        a short put — AND the short was not collateralized on its own.
        A short call with no collateral is covered by stock and needs no
        leg; a short put pledged its full strike is cash-secured and
        needs none either.
        """
        cursor = await db.execute(
            """SELECT strike, qty, collateral FROM options_positions
               WHERE context_key = ? AND underlying = ? AND option_type = ?
                 AND expiration = ? AND side = ?""",
            (context_key, underlying, option_type, float(expiration), SHORT),
        )
        needed = 0.0
        for short_strike, short_qty, collateral in await cursor.fetchall():
            short_strike = float(short_strike)
            short_qty = float(short_qty)
            collateral = float(collateral or 0.0)
            capped_by_this_leg = (
                strike > short_strike if option_type == "call"
                else strike < short_strike
            )
            if not capped_by_this_leg:
                continue
            if option_type == "call":
                # Zero pledged means stock is doing the work.
                if collateral <= 1e-9:
                    continue
            else:
                cash_secured = short_strike * short_qty * multiplier
                if collateral + 1e-6 >= cash_secured:
                    continue
            needed += short_qty
        return needed

    async def sell_option(
        self,
        context_key: str,
        *,
        contract_symbol: str,
        qty: float,
        premium: float,
        reason: Optional[str] = None,
        source: str = SOURCE_REACTIVE,
        settlement_intrinsic: Optional[float] = None,
    ) -> dict:
        """Close (some of) a long options position at the given premium.
        Atomically credits cash, records the realized PnL, and
        decrements the position (deletes the row when qty hits zero).

        `settlement_intrinsic` is used by the settlement path: when set
        the trade side is recorded as 'settle' and `premium` reflects
        per-share intrinsic value. The default path records side='sell'.

        V1 is long-only: trying to sell more than held returns an error.
        """
        if source not in VALID_SOURCES:
            raise ValueError(f"invalid source: {source!r}")
        if not _is_valid_amount(qty) or qty <= 0:
            return {"ok": False, "error": "qty must be positive and finite."}
        if not _is_valid_amount(premium) or premium < 0:
            return {"ok": False, "error": "premium must be finite and non-negative."}
        contract_symbol = contract_symbol.strip().upper()
        if not contract_symbol:
            return {"ok": False, "error": "contract_symbol required."}

        await self.ensure_portfolio(context_key)
        is_settlement = settlement_intrinsic is not None
        side = "settle" if is_settlement else SIDE_SELL

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                cursor = await db.execute(
                    """SELECT qty, avg_premium, underlying, option_type,
                              strike, expiration, multiplier, side
                       FROM options_positions
                       WHERE context_key = ? AND contract_symbol = ?""",
                    (context_key, contract_symbol),
                )
                pos_row = await cursor.fetchone()
                if pos_row is None:
                    await db.rollback()
                    return {"ok": False, "error": f"No options position in {contract_symbol}."}
                if (pos_row[7] or LONG) == SHORT:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"{contract_symbol} is short. Use "
                            f"portfolio_close_option to buy it back, or "
                            f"portfolio_write_option to add to the short."
                        ),
                    }
                old_qty, old_avg = pos_row[0], pos_row[1]
                underlying = pos_row[2]
                option_type = pos_row[3]
                strike = float(pos_row[4])
                expiration = float(pos_row[5])
                multiplier = int(pos_row[6])
                if qty > old_qty + 1e-6:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"Only hold {old_qty:g} contracts of "
                            f"{contract_symbol}; can't close {qty:g}."
                        ),
                    }
                # Snap exact-close requests to the stored qty.
                if abs(qty - old_qty) < 1e-6:
                    qty = old_qty

                # A long leg that caps a short is load-bearing, exactly
                # like shares behind a covered call: selling it would
                # leave the short uncollateralized, which is the
                # position write_option refuses to open in the first
                # place. Same rule as _short_context applies in reverse.
                # Settlement is not optional — both legs of a spread
                # expire the same day, and refusing the long here would
                # strand it until the next sweep and mark it against a
                # different spot than its own short.
                needed = 0.0 if is_settlement else await self._protective_obligation(
                    db, context_key, underlying, option_type, expiration,
                    float(strike), multiplier,
                )
                if needed > 0 and old_qty - qty < needed - 1e-6:
                    await db.rollback()
                    return {
                        "ok": False,
                        "error": (
                            f"{needed:g} of these contracts are capping "
                            f"short {underlying} {option_type}s in the same "
                            f"expiry. Close those with "
                            f"portfolio_close_option first, or sell at most "
                            f"{max(0.0, old_qty - needed):g}."
                        ),
                    }
                proceeds = qty * premium * multiplier
                realized = (premium - old_avg) * qty * multiplier
                new_qty = old_qty - qty

                if new_qty <= 1e-9:
                    await db.execute(
                        "DELETE FROM options_positions "
                        "WHERE context_key = ? AND contract_symbol = ?",
                        (context_key, contract_symbol),
                    )
                else:
                    await db.execute(
                        "UPDATE options_positions SET qty = ? "
                        "WHERE context_key = ? AND contract_symbol = ?",
                        (new_qty, context_key, contract_symbol),
                    )

                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                cash = row[0] if row else 0.0
                cash_after = cash + proceeds
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )

                cursor = await db.execute(
                    """INSERT INTO option_trades
                       (context_key, ts, contract_symbol, underlying, option_type,
                        strike, expiration, side, qty, premium, multiplier,
                        proceeds, realized_pnl, reason, source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        context_key, time.time(), contract_symbol, underlying,
                        option_type, strike, expiration,
                        side, qty, premium, multiplier, proceeds,
                        realized, reason, source,
                    ),
                )
                trade_id = cursor.lastrowid or 0
                await db.commit()
                return {
                    "ok": True,
                    "trade_id": trade_id,
                    "cash_after": cash_after,
                    "qty_after": new_qty if new_qty > 1e-9 else 0.0,
                    "realized_pnl": realized,
                    "proceeds": proceeds,
                    "underlying": underlying,
                    "option_type": option_type,
                    "strike": strike,
                    "expiration": expiration,
                    "multiplier": multiplier,
                }
            except Exception:
                await db.rollback()
                raise

    async def list_option_trades(
        self, context_key: str, *, limit: int = 20,
    ) -> list[OptionTrade]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT id, context_key, ts, contract_symbol, underlying,
                          option_type, strike, expiration, side, qty,
                          premium, multiplier, proceeds, realized_pnl,
                          reason, source
                   FROM option_trades WHERE context_key = ?
                   ORDER BY ts DESC LIMIT ?""",
                (context_key, limit),
            )
            rows = await cursor.fetchall()
        return [
            OptionTrade(
                id=r[0], context_key=r[1], ts=r[2], contract_symbol=r[3],
                underlying=r[4], option_type=r[5], strike=float(r[6]),
                expiration=float(r[7]), side=r[8], qty=float(r[9]),
                premium=float(r[10]), multiplier=int(r[11]),
                proceeds=float(r[12]),
                realized_pnl=(float(r[13]) if r[13] is not None else None),
                reason=r[14], source=r[15],
            ) for r in rows
        ]

    # ------------------------------------------------------------------
    # Tips
    # ------------------------------------------------------------------

    async def tip_total_today(
        self,
        context_key: str,
        tipper_user_hash: str,
        *,
        now_ts: Optional[float] = None,
    ) -> float:
        """Sum of this user's tips into this portfolio during the current
        ET calendar day. Used by `tip()` to enforce the cap and by the
        command/tool layer to render the remaining allowance."""
        await self._ensure_initialized()
        start, end = _et_day_bounds(now_ts)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT COALESCE(SUM(amount), 0.0) FROM tips
                   WHERE context_key = ? AND tipper_user_hash = ?
                     AND ts >= ? AND ts < ?""",
                (context_key, tipper_user_hash, start, end),
            )
            row = await cursor.fetchone()
        return float(row[0]) if row else 0.0

    async def tip(
        self,
        context_key: str,
        *,
        tipper_user_hash: str,
        tipper_label: Optional[str],
        amount: float,
        note: Optional[str] = None,
    ) -> dict:
        """Add cash to the portfolio from a chat member. Enforces the
        per-user, per-ET-day cap.

        Returns one of:
          {"ok": True, "tip_id": int, "cash_after": float,
           "today_total": float, "remaining_today": float}
          {"ok": False, "reason": "non_positive"}
          {"ok": False, "reason": "cap_exceeded",
           "today_total": float, "cap": float, "remaining_today": float}
        """
        if not _is_valid_amount(amount) or amount <= 0:
            return {"ok": False, "reason": "non_positive"}
        await self.ensure_portfolio(context_key)

        async with db_session(self) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                start, end = _et_day_bounds()
                cursor = await db.execute(
                    """SELECT COALESCE(SUM(amount), 0.0) FROM tips
                       WHERE context_key = ? AND tipper_user_hash = ?
                         AND ts >= ? AND ts < ?""",
                    (context_key, tipper_user_hash, start, end),
                )
                row = await cursor.fetchone()
                today_total = float(row[0]) if row else 0.0
                remaining = self.daily_tip_cap - today_total
                if amount > remaining + 1e-9:
                    await db.rollback()
                    return {
                        "ok": False,
                        "reason": "cap_exceeded",
                        "today_total": today_total,
                        "cap": self.daily_tip_cap,
                        "remaining_today": max(0.0, remaining),
                    }

                cursor = await db.execute(
                    """INSERT INTO tips
                       (context_key, ts, tipper_user_hash, tipper_label, amount, note)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (context_key, time.time(), tipper_user_hash,
                     tipper_label, amount, note),
                )
                tip_id = cursor.lastrowid or 0

                cursor = await db.execute(
                    "SELECT cash FROM portfolios WHERE context_key = ?",
                    (context_key,),
                )
                row = await cursor.fetchone()
                cash = row[0] if row else 0.0
                cash_after = cash + amount
                await db.execute(
                    "UPDATE portfolios SET cash = ? WHERE context_key = ?",
                    (cash_after, context_key),
                )
                await db.commit()
                return {
                    "ok": True,
                    "tip_id": tip_id,
                    "cash_after": cash_after,
                    "today_total": today_total + amount,
                    "remaining_today": remaining - amount,
                }
            except Exception:
                await db.rollback()
                raise

    async def tip_total(self, context_key: str) -> float:
        """All-time tip total for this portfolio. Used by PnL math
        (total_funded = starting_balance + tips)."""
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT COALESCE(SUM(amount), 0.0) FROM tips WHERE context_key = ?",
                (context_key,),
            )
            row = await cursor.fetchone()
        return float(row[0]) if row else 0.0

    # ------------------------------------------------------------------
    # Cron tracking (used by TradingCronWorker)
    # ------------------------------------------------------------------

    # Single source of truth for tables whose primary key (or de-facto
    # uniqueness contract) includes `context_key`. Used by both the
    # migration and any future "wipe by context" helpers.
    _BOT_SCOPED_TABLES: tuple[str, ...] = (
        "portfolios", "positions", "trades", "tips",
        "portfolio_cron_runs", "portfolio_orders",
        "options_positions", "option_trades",
    )

    async def migrate_to_bot_scope(self, default_bot_id: int) -> int:
        """One-time migration: rewrite legacy unscoped context_keys
        across every portfolio table so they carry a bot scope. Returns
        the number of rows updated (across all tables).

        Idempotent — rows already carrying `@bot:N` are skipped. Uses
        `UPDATE OR IGNORE` so the rare collision (an already-scoped row
        exists for the same scope) silently drops the duplicate legacy
        row instead of aborting the whole migration. Per-table
        transactions: partial progress sticks if one table fails, so
        a single bad row doesn't roll back every other table's fix.
        """
        # Reject 0 (the legacy sentinel) and any non-positive id —
        # bots.id is autoincrement so real ids are always >= 1.
        if not default_bot_id or default_bot_id <= 0:
            return 0
        await self._ensure_initialized()
        suffix = f"{_BOT_SCOPE_DELIM}{default_bot_id}"
        updated_total = 0
        for table in self._BOT_SCOPED_TABLES:
            try:
                async with db_session(self) as db:
                    cursor = await db.execute(
                        f"""UPDATE OR IGNORE {table}
                            SET context_key = context_key || ?
                            WHERE context_key NOT LIKE '%' || ? || '%'""",
                        (suffix, _BOT_SCOPE_DELIM),
                    )
                    await db.commit()
                    updated_total += cursor.rowcount or 0
            except Exception as e:
                # Per-table failure should not roll back other tables —
                # log loudly so the operator notices, but keep going so
                # the other tables get migrated.
                logger.error(
                    f"PortfolioStore migration: {table} failed: "
                    f"{type(e).__name__}: {e}"
                )
        if updated_total:
            logger.info(
                f"PortfolioStore: migrated {updated_total} legacy "
                f"row(s) to bot scope @bot:{default_bot_id}"
            )
        return updated_total

    async def list_portfolio_keys(self) -> list[str]:
        """Every existing portfolio's context_key — used by the cron
        worker to know which contexts to consider firing."""
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT context_key FROM portfolios ORDER BY context_key"
            )
            rows = await cursor.fetchall()
        return [r[0] for r in rows]

    async def mark_cron_fired(
        self, context_key: str, slot: str,
        *, now_ts: Optional[float] = None,
    ) -> None:
        await self._ensure_initialized()
        ts = now_ts if now_ts is not None else time.time()
        async with db_session(self) as db:
            await db.execute(
                """INSERT INTO portfolio_cron_runs (context_key, slot, last_fired_ts)
                   VALUES (?, ?, ?)
                   ON CONFLICT(context_key, slot) DO UPDATE SET
                     last_fired_ts = excluded.last_fired_ts""",
                (context_key, slot, ts),
            )
            await db.commit()

    async def cron_fired_today(
        self, context_key: str, slot: str,
        *, now_ts: Optional[float] = None,
    ) -> bool:
        """True if `(context_key, slot)` already fired during the
        current ET calendar day."""
        await self._ensure_initialized()
        start, end = _et_day_bounds(now_ts)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT last_fired_ts FROM portfolio_cron_runs
                   WHERE context_key = ? AND slot = ?""",
                (context_key, slot),
            )
            row = await cursor.fetchone()
        if row is None:
            return False
        last = float(row[0])
        return start <= last < end

    async def list_tips(
        self, context_key: str, *, limit: int = 20,
    ) -> list[Tip]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT id, context_key, ts, tipper_user_hash,
                          tipper_label, amount, note
                   FROM tips WHERE context_key = ?
                   ORDER BY ts DESC LIMIT ?""",
                (context_key, limit),
            )
            rows = await cursor.fetchall()
        return [
            Tip(
                id=r[0], context_key=r[1], ts=r[2], tipper_user_hash=r[3],
                tipper_label=r[4], amount=r[5], note=r[6],
            ) for r in rows
        ]

    # ------------------------------------------------------------------
    # Conditional orders
    # ------------------------------------------------------------------

    _ORDER_COLUMNS = (
        "id, context_key, ticker, side, kind, trigger_price, qty, "
        "dollars, close_position, reason, status, created_at, "
        "expires_at, filled_at, fill_price, fill_qty, fill_note, "
        "contract_symbol"
    )

    @staticmethod
    def _order_from_row(r) -> Order:
        return Order(
            id=r[0],
            context_key=r[1],
            ticker=r[2],
            side=r[3],
            kind=r[4],
            trigger_price=float(r[5]),
            qty=(float(r[6]) if r[6] is not None else None),
            dollars=(float(r[7]) if r[7] is not None else None),
            close_position=bool(r[8]),
            reason=r[9],
            status=r[10],
            created_at=float(r[11]),
            expires_at=(float(r[12]) if r[12] is not None else None),
            filled_at=(float(r[13]) if r[13] is not None else None),
            fill_price=(float(r[14]) if r[14] is not None else None),
            fill_qty=(float(r[15]) if r[15] is not None else None),
            fill_note=r[16],
            contract_symbol=(r[17] if len(r) > 17 else None),
        )

    async def create_order(
        self,
        context_key: str,
        *,
        ticker: str,
        side: str,
        kind: str,
        trigger_price: float,
        qty: Optional[float] = None,
        dollars: Optional[float] = None,
        close_position: bool = False,
        reason: Optional[str] = None,
        expires_at: Optional[float] = None,
        contract_symbol: Optional[str] = None,
        now_ts: Optional[float] = None,
    ) -> int:
        """Insert a pending order. Validates inputs at the persistence
        boundary as defence-in-depth — the executor does its own checks
        but the store is the last line so SQL never sees garbage.

        `contract_symbol` (when set) marks this as an options order:
        ticker is the underlying, trigger_price is the per-share
        premium, and `dollars` is forbidden (premium fluctuation makes
        the dollar→qty conversion at fill unreliable for options).
        """
        if side not in (SIDE_BUY, SIDE_SELL):
            raise ValueError(f"invalid side {side!r}")
        if kind not in VALID_ORDER_KINDS:
            raise ValueError(f"invalid kind {kind!r}")
        if not _is_valid_amount(trigger_price) or trigger_price <= 0:
            raise ValueError("trigger_price must be a positive finite number")
        is_option = contract_symbol is not None
        if is_option and dollars is not None:
            raise ValueError(
                "dollars is not supported on options orders — pass qty "
                "(contracts) or close_position instead"
            )
        # Exactly one of qty / dollars / close_position must be set.
        # `close_position` is sell-only; `dollars` is buy-only (we don't
        # know fill price at registration so we can't safely convert
        # dollars to a sell qty).
        n_set = sum(
            1 for x in (
                qty is not None, dollars is not None, bool(close_position),
            ) if x
        )
        if n_set != 1:
            raise ValueError(
                "exactly one of qty / dollars / close_position must be set"
            )
        if dollars is not None:
            if side != SIDE_BUY:
                raise ValueError("dollars is only valid on buy orders")
            if not _is_valid_amount(dollars) or dollars <= 0:
                raise ValueError("dollars must be a positive finite number")
        if qty is not None:
            if not _is_valid_amount(qty) or qty <= 0:
                raise ValueError("qty must be a positive finite number")
            if is_option and qty != int(qty):
                raise ValueError("qty must be a whole number of contracts")
        if close_position and side != SIDE_SELL:
            raise ValueError("close_position is only valid on sell orders")

        await self._ensure_initialized()
        ts = now_ts if now_ts is not None else time.time()
        async with db_session(self) as db:
            cursor = await db.execute(
                """INSERT INTO portfolio_orders
                   (context_key, ticker, side, kind, trigger_price,
                    qty, dollars, close_position, reason, status,
                    created_at, expires_at, contract_symbol)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    context_key, ticker, side, kind, float(trigger_price),
                    qty, dollars, 1 if close_position else 0,
                    reason, ORDER_PENDING, ts, expires_at,
                    contract_symbol,
                ),
            )
            await db.commit()
            return cursor.lastrowid or 0

    async def get_order(self, order_id: int) -> Optional[Order]:
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                f"SELECT {self._ORDER_COLUMNS} FROM portfolio_orders "
                f"WHERE id = ?",
                (order_id,),
            )
            row = await cursor.fetchone()
        return self._order_from_row(row) if row else None

    async def list_pending_orders(self) -> list[Order]:
        """Every pending order across all portfolios — the watcher's
        primary read. Sorted by ticker first so a single grouped pass
        can fetch one quote per ticker."""
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                f"SELECT {self._ORDER_COLUMNS} FROM portfolio_orders "
                f"WHERE status = ? "
                f"ORDER BY ticker, created_at",
                (ORDER_PENDING,),
            )
            rows = await cursor.fetchall()
        return [self._order_from_row(r) for r in rows]

    async def list_orders_by_ids(
        self, ids: list[int],
    ) -> list[Order]:
        """Bulk fetch by id list. Used by the watcher's notify path so
        we don't make N+1 round-trips after a tick. Empty list →
        empty result, never queries SQL."""
        if not ids:
            return []
        await self._ensure_initialized()
        # Cap the IN clause width — sqlite tolerates ~999 placeholders
        # but the watcher pre-tick set is bounded by
        # _MAX_PENDING_ORDERS_PER_CONTEXT × #contexts, well under that.
        # Still, slice defensively against pathological inputs.
        ids_capped = list(ids)[:500]
        placeholders = ",".join("?" for _ in ids_capped)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                f"SELECT {self._ORDER_COLUMNS} FROM portfolio_orders "
                f"WHERE id IN ({placeholders})",
                ids_capped,
            )
            rows = await cursor.fetchall()
        return [self._order_from_row(r) for r in rows]

    async def list_orders_for_context(
        self,
        context_key: str,
        *,
        statuses: Optional[set[str]] = None,
        limit: int = 50,
    ) -> list[Order]:
        """All orders for a context, filtered by status set (default:
        pending only). Used by status display + admin UI."""
        await self._ensure_initialized()
        if statuses is None:
            statuses = {ORDER_PENDING}
        invalid = statuses - VALID_ORDER_STATUSES
        if invalid:
            raise ValueError(f"invalid statuses: {invalid}")
        # Build the IN clause dynamically — sqlite has no native array.
        placeholders = ",".join("?" for _ in statuses)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                f"SELECT {self._ORDER_COLUMNS} FROM portfolio_orders "
                f"WHERE context_key = ? AND status IN ({placeholders}) "
                f"ORDER BY created_at DESC LIMIT ?",
                (context_key, *statuses, limit),
            )
            rows = await cursor.fetchall()
        return [self._order_from_row(r) for r in rows]

    async def cancel_order(
        self,
        order_id: int,
        *,
        context_key: Optional[str] = None,
        now_ts: Optional[float] = None,
    ) -> str:
        """Move pending → cancelled. `context_key` (when supplied)
        scopes the cancellation: an LLM acting in chat A can never
        cancel chat B's orders even if it hallucinates a stale id.
        Returns 'ok', 'not_found', 'wrong_context', or 'not_pending'.
        """
        await self._ensure_initialized()
        ts = now_ts if now_ts is not None else time.time()
        async with db_session(self) as db:
            cursor = await db.execute(
                "SELECT context_key, status FROM portfolio_orders "
                "WHERE id = ?",
                (order_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return "not_found"
            if context_key is not None and row[0] != context_key:
                return "wrong_context"
            if row[1] != ORDER_PENDING:
                return "not_pending"
            await db.execute(
                "UPDATE portfolio_orders SET status = ?, filled_at = ? "
                "WHERE id = ? AND status = ?",
                (ORDER_CANCELLED, ts, order_id, ORDER_PENDING),
            )
            await db.commit()
        return "ok"

    async def claim_for_fill(self, order_id: int) -> bool:
        """Atomically move pending → in_flight to claim an order for
        firing. Returns True if the claim succeeded (caller should
        proceed to execute), False if the row wasn't pending (already
        cancelled, expired, in flight elsewhere, or filled).

        This is the at-most-once guarantee: only one tick can claim a
        given order. If the process crashes after claim but before
        finalize, the row stays `in_flight` permanently — visible in
        admin/logs but invisible to list_pending_orders, so it can
        never be re-fired and double-debit cash. The trade row in
        `trades` (committed atomically inside execute_buy/sell) is
        the source of truth for what actually happened."""
        await self._ensure_initialized()
        async with db_session(self) as db:
            cursor = await db.execute(
                "UPDATE portfolio_orders SET status = ? "
                "WHERE id = ? AND status = ?",
                (ORDER_IN_FLIGHT, order_id, ORDER_PENDING),
            )
            await db.commit()
        return (cursor.rowcount or 0) > 0

    async def list_in_flight_orders(self) -> list[Order]:
        """Orders stuck in claim state, used by startup reconciliation
        and admin tooling. In normal operation this list is empty —
        every claim should be followed by a finalize within ~1s."""
        await self._ensure_initialized()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                f"SELECT {self._ORDER_COLUMNS} FROM portfolio_orders "
                f"WHERE status = ? ORDER BY created_at",
                (ORDER_IN_FLIGHT,),
            )
            rows = await cursor.fetchall()
        return [self._order_from_row(r) for r in rows]

    async def mark_order_filled(
        self,
        order_id: int,
        *,
        fill_price: float,
        fill_qty: float,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Stamp a successful fill. UPDATE matches BOTH pending and
        in_flight: legacy callers (predictions resolver, admin UI)
        haven't gone through claim_for_fill, while the watcher path
        does. Either way we transition to `filled` exactly once."""
        await self._ensure_initialized()
        ts = now_ts if now_ts is not None else time.time()
        async with db_session(self) as db:
            cursor = await db.execute(
                "UPDATE portfolio_orders "
                "SET status = ?, filled_at = ?, fill_price = ?, fill_qty = ? "
                "WHERE id = ? AND status IN (?, ?)",
                (
                    ORDER_FILLED, ts, float(fill_price), float(fill_qty),
                    order_id, ORDER_PENDING, ORDER_IN_FLIGHT,
                ),
            )
            await db.commit()
        return (cursor.rowcount or 0) > 0

    async def mark_order_failed(
        self,
        order_id: int,
        *,
        note: str,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Trigger fired but execute_buy/sell rejected — record the
        reason and stop polling this order. We do not auto-retry; the
        bot can place a new order if it still wants the action.

        Like mark_order_filled, accepts both pending and in_flight as
        the source state so the watcher's claim-then-finalize path and
        any direct-from-pending path both end here cleanly."""
        await self._ensure_initialized()
        ts = now_ts if now_ts is not None else time.time()
        async with db_session(self) as db:
            cursor = await db.execute(
                "UPDATE portfolio_orders "
                "SET status = ?, filled_at = ?, fill_note = ? "
                "WHERE id = ? AND status IN (?, ?)",
                (
                    ORDER_FAILED, ts, note[:400],
                    order_id, ORDER_PENDING, ORDER_IN_FLIGHT,
                ),
            )
            await db.commit()
        return (cursor.rowcount or 0) > 0

    async def expire_stale_orders(
        self,
        *,
        now_ts: Optional[float] = None,
    ) -> int:
        """Move past-expiry pending orders to status='expired'. Returns
        the number of rows moved. Called by the watcher on each tick."""
        await self._ensure_initialized()
        ts = now_ts if now_ts is not None else time.time()
        async with db_session(self) as db:
            cursor = await db.execute(
                "UPDATE portfolio_orders "
                "SET status = ?, filled_at = ? "
                "WHERE status = ? AND expires_at IS NOT NULL "
                "AND expires_at <= ?",
                (ORDER_EXPIRED, ts, ORDER_PENDING, ts),
            )
            await db.commit()
        return cursor.rowcount or 0

"""Prices say when they traded, and show pre-market / after-hours moves."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.commands import stock_commands
from src.commands.base import CommandContext
from src.commands.stock_commands import ET, ChartCommand, PriceCommand, QuoteCommand
from src.providers import yahoo
from src.providers.base import HistoricalBar, Quote
from src.providers.massive import MassiveProvider


# Friday 19 December 2025, 4:00 PM ET
CLOSE = datetime(2025, 12, 19, 16, 0, tzinfo=ET)


def info(**overrides):
    base = {
        "regularMarketPrice": 180.0,
        "regularMarketPreviousClose": 175.0,
        "regularMarketVolume": 1000,
        "regularMarketTime": int(CLOSE.timestamp()),
        "marketState": "POST",
        "shortName": "NVIDIA",
    }
    base.update(overrides)
    return base


@pytest.fixture
def yahoo_quote(monkeypatch):
    def fetch(**overrides):
        ticker = SimpleNamespace(info=info(**overrides))
        monkeypatch.setattr(yahoo.yf, "Ticker", lambda symbol: ticker)
        return yahoo.YahooFinanceProvider()._get_quote_sync("NVDA")
    return fetch


@pytest.fixture
def at(monkeypatch):
    """Freeze the clock the command formats against."""
    def freeze(when):
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return when.astimezone(tz)
        monkeypatch.setattr(stock_commands, "datetime", Clock)
    return freeze


async def run(command, *quotes):
    providers = SimpleNamespace(
        get_quote=AsyncMock(return_value=quotes[0]),
        get_quotes=AsyncMock(return_value={q.symbol: q for q in quotes}),
    )
    args = [q.symbol for q in quotes]
    ctx = CommandContext(
        sender="+15550000001", group_id="g", raw_message="", command="price",
        args=args,
    )
    return (await command(providers).execute(ctx)).text


def quote(symbol="NVDA", price=180.0, **fields):
    return Quote(
        symbol=symbol, price=price, change=1.0, change_percent=0.5, volume=10,
        timestamp=datetime.now(), provider="test", **fields,
    )


def test_after_hours_price_is_read_and_its_change_computed(yahoo_quote):
    # Yahoo's own percent is a fraction on one endpoint and a percent on another
    q = yahoo_quote(postMarketPrice=162.0, postMarketChangePercent=-0.1)
    assert q.price == 180.0
    assert (q.extended_label, q.extended_price) == ("After hours", 162.0)
    assert q.extended_change_percent == pytest.approx(-10.0)
    assert q.market_time == CLOSE.astimezone(timezone.utc)


def test_pre_market_uses_the_pre_market_price(yahoo_quote):
    q = yahoo_quote(marketState="PRE", preMarketPrice=185.0, postMarketPrice=162.0)
    assert (q.extended_label, q.extended_price) == ("Pre-market", 185.0)


@pytest.mark.parametrize("state", ["CLOSED", "POSTPOST", "PREPRE"])
def test_the_last_after_hours_price_stands_while_shut(yahoo_quote, state):
    q = yahoo_quote(marketState=state, postMarketPrice=162.0)
    assert (q.market_state, q.extended_price) == ("closed", 162.0)


def test_regular_session_ignores_leftover_extended_prices(yahoo_quote):
    q = yahoo_quote(marketState="REGULAR", postMarketPrice=162.0, preMarketPrice=1.0)
    assert q.extended_price is None


def test_an_after_hours_trade_from_an_earlier_day_is_dropped(yahoo_quote):
    earlier = int((CLOSE - timedelta(days=1)).timestamp())
    q = yahoo_quote(postMarketPrice=162.0, postMarketTime=earlier)
    assert q.extended_price is None


@pytest.mark.parametrize("value", [None, "4:00PM EST", 0, float("nan"), float("inf")])
def test_an_unusable_time_or_price_does_not_lose_the_quote(yahoo_quote, value):
    q = yahoo_quote(regularMarketTime=value, postMarketPrice=value)
    assert (q.price, q.market_time, q.extended_price) == (180.0, None, None)


async def test_price_shows_when_it_traded_and_the_after_hours_move(at):
    at(CLOSE + timedelta(hours=2))
    text = await run(PriceCommand, quote(
        market_time=CLOSE, market_state="post",
        extended_price=162.0, extended_label="After hours",
    ))
    assert "as of 4:00 PM ET" in text
    assert "After hours: $162.00 (-10.00%)" in text


async def test_an_earlier_days_close_is_dated(at):
    at(CLOSE + timedelta(days=2))
    text = await run(PriceCommand, quote(market_time=CLOSE, market_state="closed"))
    assert "as of Fri Dec 19, 4:00 PM ET" in text
    assert text.endswith("Market closed")


async def test_an_unknown_trade_time_is_not_passed_off_as_one(at):
    at(CLOSE + timedelta(hours=2))
    text = await run(PriceCommand, quote())
    assert "checked 6:00 PM ET" in text
    assert "as of" not in text and "closed" not in text


async def test_several_symbols_each_get_their_own_note(at):
    at(CLOSE + timedelta(hours=2))
    text = await run(
        PriceCommand,
        quote("NVDA", market_time=CLOSE, market_state="post",
              extended_price=162.0, extended_label="After hours"),
        quote("BTC-USD", market_time=CLOSE + timedelta(hours=2),
              market_state="regular"),
    )
    nvda, btc, *_, footer = text.splitlines()
    assert "After hours: $162.00 (-10.00%)" in nvda
    assert "hours" not in btc
    assert "checked 6:00 PM ET" in footer


async def test_a_chart_caption_carries_the_move(at):
    at(CLOSE + timedelta(hours=2))
    bar = HistoricalBar(CLOSE, 170.0, 181.0, 169.0, 180.0, 10)
    providers = SimpleNamespace(
        get_historical=AsyncMock(return_value=[bar] * 30),
        get_quote=AsyncMock(return_value=quote(
            market_time=CLOSE, market_state="post",
            extended_price=162.0, extended_label="After hours",
        )),
    )
    command = ChartCommand(providers)
    command._generator = SimpleNamespace(generate=lambda *a, **k: "png")
    result = await command.execute(CommandContext(
        sender="+1", group_id="g", raw_message="", command="chart", args=["NVDA"],
    ))
    assert result.text.endswith("as of 4:00 PM ET\nAfter hours: $162.00 (-10.00%)")


@pytest.mark.parametrize("symbol,unit", [("NVDA", 1e9), ("BTC-USD", 1e3)])
async def test_polygon_trade_times_use_each_markets_unit(monkeypatch, symbol, unit):
    provider = MassiveProvider("key")
    monkeypatch.setattr(provider, "_request", AsyncMock(return_value={"ticker": {
        "lastTrade": {"p": 5.0, "t": int(CLOSE.timestamp() * unit)},
        "prevDay": {"c": 4.0},
    }}))
    assert (await provider.get_quote(symbol)).market_time == CLOSE


async def test_quote_carries_the_time_and_the_move_too(at):
    at(CLOSE + timedelta(hours=2))
    text = await run(QuoteCommand, quote(
        market_time=CLOSE, market_state="post",
        extended_price=162.0, extended_label="After hours",
    ))
    assert "as of 4:00 PM ET" in text
    assert "After hours: $162.00 (-10.00%)" in text

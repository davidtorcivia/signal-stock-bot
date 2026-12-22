"""Turning what people type into the symbol that gets quoted."""

import pytest
import yfinance

from src.commands.base import CommandContext
from src.commands.stock_commands import (
    FundamentalsCommand,
    PriceCommand,
    QuoteCommand,
    validate_symbol,
)
from src.providers import SymbolNotFoundError
from src.utils import symbols
from src.utils.symbols import join_names, resolve_symbol


@pytest.fixture(autouse=True)
def searches(monkeypatch):
    """Record network searches instead of making them."""
    asked = []

    async def fake_search(query):
        asked.append(query)
        return None

    monkeypatch.setattr(symbols, "search_yahoo", fake_search)
    return asked


@pytest.mark.asyncio
@pytest.mark.parametrize("typed, symbol", [
    ("BTC", "BTC-USD"), ("btc", "BTC-USD"), ("ETH", "ETH-USD"),
    ("VIX", "^VIX"), ("SPX", "^GSPC"), ("spx", "^GSPC"), ("DXY", "DX-Y.NYB"),
])
async def test_coins_and_indexes_mean_the_same_in_either_case(typed, symbol, searches):
    assert (await resolve_symbol(typed))[0] == symbol
    assert searches == []


@pytest.mark.asyncio
@pytest.mark.parametrize("ticker", ["GOLD", "LINK", "DOT", "CORN", "AAPL"])
async def test_other_upper_case_input_stays_a_literal_ticker(ticker, searches):
    assert await resolve_symbol(ticker) == (ticker, None)
    assert searches == []


@pytest.mark.asyncio
async def test_company_names_are_looked_up_on_yahoo_once(monkeypatch, searches):
    monkeypatch.undo()
    monkeypatch.setattr(symbols, "_SEARCH_CACHE", symbols.TTLCache())
    asked = []

    class _Search:
        def __init__(self, query, **kwargs):
            asked.append(query)
            self.quotes = {
                "celsius": [
                    {"symbol": "CELH260117C00030000", "quoteType": "OPTION"},
                    {"symbol": "CELH", "quoteType": "EQUITY", "shortname": "Celsius Holdings"},
                ],
                "nvda": [
                    {"symbol": "NVDL", "quoteType": "ETF", "shortname": "2x NVDA"},
                    {"symbol": "NVDA", "quoteType": "EQUITY", "shortname": "NVIDIA"},
                ],
            }.get(query, [])

    monkeypatch.setattr(yfinance, "Search", _Search)
    assert await resolve_symbol("celsius") == ("CELH", "Celsius Holdings")
    assert await resolve_symbol("nvda") == ("NVDA", "NVIDIA")
    assert await resolve_symbol("qwertyu") == ("QWERTYU", None)
    assert await resolve_symbol("Celsius") == ("CELH", "Celsius Holdings")
    assert asked == ["celsius", "nvda", "qwertyu"]


@pytest.mark.asyncio
async def test_symbols_with_punctuation_are_not_searched(searches):
    for typed in ("btc-usd", "brk.b", "^gspc", "gc=f"):
        assert await resolve_symbol(typed) == (typed.upper(), None)
    assert searches == []
    await resolve_symbol("coca-cola")
    assert searches == ["coca-cola"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(symbols.SYMBOL_ALIASES))
async def test_every_known_name_gives_a_symbol_the_commands_accept(name):
    symbol, _ = await resolve_symbol(name)
    assert validate_symbol(symbol) == (True, symbol)


def test_malformed_symbols_are_still_rejected():
    for bad in ("A--B", "A.B.C.D", "-A", "A-"):
        assert not validate_symbol(bad)[0]


@pytest.mark.asyncio
async def test_names_that_moved_ticker():
    assert (await resolve_symbol("square"))[0] == "XYZ"
    assert (await resolve_symbol("2y"))[0] != "^IRX"  # the 13-week bill
    assert (await resolve_symbol("twitter"))[0] != "X"


def _ctx(command, text):
    return CommandContext(
        sender="+15550001111", group_id=None, raw_message=f"!{command} {text}",
        command=command, args=text.split(),
    )


def test_join_names_rejoins_only_names_it_knows():
    assert join_names("10 year treasury AAPL bank of america".split()) == [
        "10 year", "treasury", "AAPL", "bank of america",
    ]
    assert join_names(["AAPL", "MSFT"]) == ["AAPL", "MSFT"]
    assert join_names([]) == []


@pytest.mark.asyncio
async def test_multi_word_names_work_in_price_quote_and_info(
    mock_provider_manager, sample_quote,
):
    pm = mock_provider_manager
    pm.get_quote.return_value = sample_quote
    pm.get_fundamentals.side_effect = SymbolNotFoundError("n/a")
    await PriceCommand(pm).execute(_ctx("price", "10 year treasury"))
    pm.get_quote.assert_awaited_with("^TNX")
    await PriceCommand(pm).execute(_ctx("price", "bank of america"))
    pm.get_quote.assert_awaited_with("BAC")
    await QuoteCommand(pm).execute(_ctx("quote", "wells fargo"))
    pm.get_quote.assert_awaited_with("WFC")
    await FundamentalsCommand(pm).execute(_ctx("info", "home depot"))
    pm.get_fundamentals.assert_awaited_with("HD")
    await FundamentalsCommand(pm).execute(_ctx("info", "aapl"))
    pm.get_fundamentals.assert_awaited_with("AAPL")


@pytest.mark.asyncio
@pytest.mark.parametrize("module, cls, text, symbol", [
    ("ta_commands", "TechnicalAnalysisCommand", "general motors", "GM"),
    ("ta_commands", "RSICommand", "general motors", "GM"),
    ("stock_commands", "ChartCommand", "bank of america 3m", "BAC"),
    ("news_commands", "NewsCommand", "wells fargo 3", "WFC"),
    ("earnings_commands", "EarningsCommand", "home depot", "HD"),
    ("analytics_commands", "RatingCommand", "home depot", "HD"),
    ("analytics_commands", "CorrelationCommand", "general motors home depot", "HD"),
])
async def test_multi_word_names_reach_every_command_whole(
    monkeypatch, mock_provider_manager, module, cls, text, symbol,
):
    import importlib

    import src.utils

    asked = []

    async def stop_after(query):
        asked.append((await resolve_symbol(query))[0])
        if asked[-1] == symbol:
            raise LookupError
        return asked[-1], None

    monkeypatch.setattr(src.utils, "resolve_symbol", stop_after)
    command = getattr(importlib.import_module(f"src.commands.{module}"), cls)(mock_provider_manager)
    with pytest.raises(LookupError):
        await command.execute(_ctx(command.name, text))


@pytest.mark.asyncio
async def test_time_span_in_a_price_question_is_not_a_ticker(dispatcher, searches):
    from types import SimpleNamespace

    asked = []

    async def execute(ctx):
        asked.extend(ctx.args)
        return SimpleNamespace(success=True, text="ok", attachments=None)

    dispatcher.commands["price"].execute = execute
    await dispatcher.dispatch(sender="+1", message="how's tesla price over last 3 months")
    assert asked == ["TSLA"]

"""Turning what people type into the symbol that gets quoted."""

import pytest

from src.utils import symbols
from src.utils.symbols import resolve_symbol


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

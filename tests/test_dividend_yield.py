"""Yahoo sends dividendYield as a percentage: 2.9 means 2.9%."""

import pytest

from src.commands.base import CommandContext
from src.commands.earnings_commands import DividendCommand
from src.commands.stock_commands import FundamentalsCommand
from src.providers import ProviderManager, YahooFinanceProvider


@pytest.fixture
def coca_cola(monkeypatch):
    class _Ticker:
        def __init__(self, symbol):
            self.info = {
                "shortName": "Coca-Cola", "dividendYield": 2.9,
                "dividendRate": 2.04, "payoutRatio": 0.68,
                "fiveYearAvgDividendYield": 3.0,
            }
            self.dividends = None

    monkeypatch.setattr("yfinance.Ticker", _Ticker)


def _ctx(command):
    return CommandContext(
        sender="+15550001111", group_id=None, raw_message=f"!{command} KO",
        command=command, args=["KO"],
    )


@pytest.mark.asyncio
async def test_info_shows_the_yield_yahoo_meant(coca_cola):
    pm = ProviderManager()
    pm.add_provider(YahooFinanceProvider())
    result = await FundamentalsCommand(pm).execute(_ctx("info"))
    assert "Dividend Yield: 2.90%" in result.text


@pytest.mark.asyncio
async def test_dividend_shows_the_yield_yahoo_meant(coca_cola, mock_provider_manager):
    result = await DividendCommand(mock_provider_manager).execute(_ctx("dividend"))
    assert "Yield: 2.90%" in result.text.splitlines()
    assert "Payout Ratio: 68.0%" in result.text

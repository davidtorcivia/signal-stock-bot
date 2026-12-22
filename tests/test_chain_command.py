"""!chain shows the strikes around the money, not the first of the list."""

import datetime as dt
from unittest.mock import AsyncMock

import pytest

from src.commands.base import CommandContext
from src.commands.stock_commands import ChainCommand
from src.providers import ProviderError
from src.providers.base import OptionQuote


def _contract(kind, strike, day):
    return OptionQuote(
        symbol=f"SPY{day}{kind}{strike}", underlying="SPY",
        expiration=dt.datetime(2026, 12, day), strike=float(strike), type=kind,
        price=1.0, change=0, change_percent=0, volume=1, open_interest=1,
        implied_volatility=None, greeks=None, timestamp=dt.datetime.now(),
        provider="test",
    )


async def _chain(pm, *args):
    pm.get_options_chain = AsyncMock(return_value=[
        _contract(kind, strike, day)
        for day in (24, 31) for kind in ("call", "put") for strike in range(665, 716)
    ])
    result = await ChainCommand(pm).execute(CommandContext(
        sender="+15550001111", group_id=None, raw_message="!chain",
        command="chain", args=list(args),
    ))
    assert result.success, result.text
    return result.text


def _strikes(text, letter):
    return [
        float(line.split("$")[1].split()[0])
        for line in text.splitlines() if line.startswith(f"  {letter} $")
    ]


@pytest.mark.asyncio
async def test_calls_and_puts_around_the_price_for_the_next_expiry(
    mock_provider_manager, sample_quote,
):
    sample_quote.price = 690.4
    mock_provider_manager.get_quote.return_value = sample_quote
    text = await _chain(mock_provider_manager, "SPY")
    assert "SPY at $690.40 (24/102 shown)" in text
    assert _strikes(text, "C") == _strikes(text, "P") == list(range(685, 697))
    assert "2026-12-31" not in text
    assert "+78 more" in text


@pytest.mark.asyncio
async def test_a_failed_quote_falls_back_to_the_middle_strike(mock_provider_manager):
    mock_provider_manager.get_quote.side_effect = ProviderError("down")
    text = await _chain(mock_provider_manager, "SPY", "2026-12-24")
    assert 690 in _strikes(text, "C") and 690 in _strikes(text, "P")

"""RSI matches charting sites, in !rsi and on the chart panel."""

import pandas as pd
import pytest

from src.charts.generator import calculate_rsi as panel_rsi
from src.commands.base import CommandContext
from src.commands.ta_commands import RSICommand, calculate_rsi

# The worked example from StockCharts' RSI page, and the values it gives.
CLOSES = [
    44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245,
    45.8433, 46.0826, 45.8931, 46.0328, 45.6140, 46.2820, 46.2820, 46.0028,
    46.0328, 46.4116, 46.2222, 45.6439, 46.2122,
]
EXPECTED = [70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93]


def test_rsi_uses_wilders_smoothing():
    got = [calculate_rsi(CLOSES[:n]) for n in range(15, len(CLOSES) + 1)]
    assert got == pytest.approx(EXPECTED, abs=0.1)


def test_the_chart_panel_agrees_with_the_command():
    panel = panel_rsi(pd.Series(CLOSES))
    assert list(panel[14:]) == pytest.approx(
        [calculate_rsi(CLOSES[:n]) for n in range(15, len(CLOSES) + 1)],
    )
    assert set(panel[:14]) == {50}


@pytest.mark.parametrize("closes, value", [
    (list(range(100, 140)), 100),   # only rose
    (list(range(140, 100, -1)), 0),  # only fell
    ([100] * 40, 50),               # did not move
])
def test_one_sided_and_flat_prices(closes, value):
    assert calculate_rsi(closes) == value
    assert panel_rsi(pd.Series(closes, dtype=float)).iloc[-1] == value


@pytest.mark.asyncio
async def test_rsi_command_loads_enough_history_to_settle(mock_provider_manager):
    ctx = CommandContext(
        sender="+15550001111", group_id=None, raw_message="!rsi AAPL",
        command="rsi", args=["AAPL"],
    )
    await RSICommand(mock_provider_manager).execute(ctx)
    mock_provider_manager.get_historical.assert_awaited_once_with("AAPL", "1y", "1d")


def test_too_few_bars():
    assert calculate_rsi([1, 2, 3]) is None
    assert list(panel_rsi(pd.Series([1.0, 2.0, 3.0]))) == [50, 50, 50]

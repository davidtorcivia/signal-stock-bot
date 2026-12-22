"""What the overlays on !chart actually draw."""

import datetime as dt
from zoneinfo import ZoneInfo

import matplotlib
import mplfinance as mpf
import pandas as pd
import pytest

from src.charts import ChartGenerator, ChartOptions
from src.commands.base import CommandContext
from src.commands.stock_commands import ChartCommand
from src.providers import HistoricalBar

NEW_YORK = ZoneInfo("America/New_York")


def _bars(closes, tz=NEW_YORK, last=dt.date(2026, 12, 18)):
    """Daily bars ending on `last`, stamped at midnight in `tz`."""
    first = dt.datetime(last.year, last.month, last.day, tzinfo=tz)
    n = len(closes)
    return [
        HistoricalBar(
            timestamp=first - dt.timedelta(days=n - 1 - i),
            open=float(c), high=float(c) + 1, low=float(c) - 1, close=float(c), volume=100,
        )
        for i, c in enumerate(closes)
    ]


@pytest.fixture
def drawn(monkeypatch):
    """The (frame, options) mplfinance was asked to draw, and draw it too."""
    calls = []
    real_plot = mpf.plot

    def plot(df, **kwargs):
        calls.append((df, kwargs))
        return real_plot(df, **kwargs)

    monkeypatch.setattr(mpf, "plot", plot)
    yield calls
    matplotlib.pyplot.close("all")


def _overlays(drawn):
    return [plot["data"] for plot in drawn[-1][1].get("addplot", [])]


def test_an_average_starts_only_once_it_has_enough_bars(drawn):
    ChartGenerator().generate(
        "AAPL", _bars(range(100, 160)), options=ChartOptions(sma_periods=[50, 200]),
    )
    [sma50] = _overlays(drawn)  # 60 bars: no 200-bar average to draw
    assert sma50[:49].isna().all()
    assert sma50.iloc[49] == pytest.approx(sum(range(100, 150)) / 50)


@pytest.mark.asyncio
async def test_chart_loads_earlier_bars_so_sma200_covers_the_whole_year(
    mock_provider_manager, sample_quote, drawn,
):
    mock_provider_manager.get_quote.return_value = sample_quote
    longer = _bars([100 + i * 0.1 for i in range(500)])
    periods = []

    async def get_historical(symbol, period, interval):
        periods.append(period)
        return longer if period == "2y" else longer[-250:]

    mock_provider_manager.get_historical.side_effect = get_historical
    result = await ChartCommand(mock_provider_manager).execute(CommandContext(
        sender="+15550001111", group_id=None, raw_message="!chart",
        command="chart", args=["AAPL", "1y", "-sma200"],
    ))
    assert result.success, result.text
    assert periods == ["1y", "2y"]
    assert len(drawn[-1][0]) == 250
    [sma200] = _overlays(drawn)
    assert sma200.iloc[0] == pytest.approx(
        sum(b.close for b in longer[51:251]) / 200,
    )

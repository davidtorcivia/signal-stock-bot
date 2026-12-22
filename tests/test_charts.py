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


@pytest.mark.parametrize("tz", [NEW_YORK, dt.timezone.utc, None])
def test_a_comparison_line_is_drawn_in_percent_whatever_its_timestamps(tz, drawn):
    """Stocks are stamped midnight New York, coins midnight UTC, and some
    providers send no timezone at all."""
    ChartGenerator().generate(
        "AAPL", _bars([200, 210, 220]),
        options=ChartOptions(
            comparison_symbol="BTC-USD", comparison_bars=_bars([1000, 1200, 900], tz=tz),
        ),
    )
    frame, _ = drawn[-1]
    assert list(frame["Close"]) == pytest.approx([0, 5, 10])
    [line] = _overlays(drawn)
    assert list(line) == pytest.approx([0, 20, -10])


def test_a_coin_compared_with_a_stock_holds_fridays_close_over_the_weekend(drawn):
    coin = _bars([100, 101, 102, 103], tz=dt.timezone.utc, last=dt.date(2026, 12, 21))
    friday, monday = _bars([50, 0, 0, 60], last=dt.date(2026, 12, 21))[::3]
    ChartGenerator().generate("BTC-USD", coin, options=ChartOptions(
        comparison_symbol="AAPL", comparison_bars=[friday, monday],
    ))
    [line] = _overlays(drawn)
    assert list(line) == pytest.approx([0, 0, 0, 20])


def test_overlays_share_the_percent_axis_when_comparing(drawn):
    ChartGenerator().generate("AAPL", _bars([110, 121]), options=ChartOptions(
        chart_type="candle", sma_periods=[2], earlier_closes=[99.0],
        comparison_symbol="MSFT", comparison_bars=_bars([400, 440]),
    ))
    sma, line = _overlays(drawn)
    assert list(sma) == pytest.approx([-5, 5])
    assert list(line) == pytest.approx([0, 10])


def test_overlays_use_the_price_axis_and_fit_on_it(drawn):
    ChartGenerator().generate("NVDA", _bars([200, 210]), options=ChartOptions(
        sma_periods=[2], earlier_closes=[20.0], bollinger=True,
    ))
    _, kwargs = drawn[-1]
    assert all(plot["secondary_y"] is False for plot in kwargs["addplot"])
    low, high = kwargs["ylim"]
    assert low < 110 and high > 211  # the average starts at 110

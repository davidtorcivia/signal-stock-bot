"""
Chart generator for stock price visualizations.

Uses mplfinance for professional-grade financial charts.
Automatically handles market hour gaps (no weekend/overnight jumps).
Supports technical indicators: SMA, Bollinger Bands, RSI.
"""

import io
import base64
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use('Agg')  # Headless backend

import numpy as np
import pandas as pd
import mplfinance as mpf

from ..providers import HistoricalBar

logger = logging.getLogger(__name__)


# Period/interval mappings for user-friendly input
PERIOD_MAPPINGS = {
    "1d": ("1d", "5m"),      # 1 day, 5-min bars
    "5d": ("5d", "15m"),     # 5 days, 15-min bars
    "1w": ("5d", "15m"),     # 1 week (alias)
    "1m": ("1mo", "1h"),     # 1 month, hourly bars
    "3m": ("3mo", "1d"),     # 3 months, daily
    "6m": ("6mo", "1d"),     # 6 months, daily
    "1y": ("1y", "1d"),      # 1 year, daily
    "ytd": ("ytd", "1d"),    # Year to date
    "5y": ("5y", "1wk"),     # 5 years, weekly
    "max": ("max", "1mo"),   # All time, monthly
}

# What to fetch, at the same interval, for a 200-bar average to exist at the
# left edge of each chart. "max" has nothing earlier.
EARLIER_BARS_PERIOD = {
    "1d": "5d",
    "5d": "1mo",
    "1mo": "3mo",
    "3mo": "2y",
    "6mo": "2y",
    "1y": "2y",
    "ytd": "2y",
    "5y": "10y",
}


@dataclass
class ChartOptions:
    """Options for chart generation."""
    chart_type: str = "line"  # "line" or "candle"
    sma_periods: list[int] = field(default_factory=list)  # e.g., [20, 50, 200]
    earlier_closes: list[float] = field(default_factory=list)  # Before the first bar, for the SMAs
    bollinger: bool = False   # Add Bollinger Bands
    rsi: bool = False         # Add RSI panel
    show_volume: bool = True
    # Comparison symbol overlay
    comparison_symbol: Optional[str] = None
    comparison_bars: Optional[list] = None  # HistoricalBar list
    # Formatting
    value_format: str = "${:,.2f}"  # Format string for price/value
    y_label: Optional[str] = None   # Custom Y-axis label (e.g. "Percent", "Billions")
    fill_area: bool = False         # Fill area under line (aesthetic)
    line_color: Optional[str] = None # Custom line color


# SMA line colors
SMA_COLORS = {
    20: '#FFD700',   # Gold
    50: '#00BFFF',   # Deep Sky Blue
    200: '#FF69B4',  # Hot Pink
}


def create_dark_style():
    """Create professional dark theme for mplfinance."""
    
    mc = mpf.make_marketcolors(
        up='#00C853',      # Green for up
        down='#FF1744',    # Red for down
        edge='inherit',
        wick='inherit',
        volume='inherit',
    )
    
    style = mpf.make_mpf_style(
        base_mpf_style='nightclouds',
        marketcolors=mc,
        facecolor='#000000',
        edgecolor='#333333',
        figcolor='#000000',
        gridcolor='#222222',
        gridstyle=':',
        gridaxis='both',
        y_on_right=False,
        rc={
            'axes.labelcolor': '#888888',
            'axes.titlecolor': '#FFFFFF',
            'xtick.color': '#888888',
            'ytick.color': '#888888',
            'font.size': 9,
        }
    )
    
    return style


def _align(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """The latest value of `series` at each point of `index`.

    A stock's daily bar is stamped midnight in New York and a coin's midnight
    UTC, and some providers send no timezone, so the stamps never match as
    they are. Daily and longer bars are matched on the date they show.
    """
    daily = pd.Series(index).diff().median() >= pd.Timedelta(hours=20)

    def comparable(stamps: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if daily:
            return stamps.tz_localize(None).normalize()
        return stamps.tz_localize("UTC") if stamps.tz is None else stamps.tz_convert("UTC")

    series = series.set_axis(comparable(series.index)).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    aligned = series.reindex(comparable(index), method="ffill").bfill()
    return aligned.set_axis(index)


def calculate_sma(closes: pd.Series, period: int) -> pd.Series:
    """Calculate Simple Moving Average; empty until there are `period` closes."""
    return closes.rolling(window=period).mean()


def calculate_bollinger_bands(closes: pd.Series, period: int = 20, std_dev: float = 2.0):
    """Calculate Bollinger Bands (middle, upper, lower)."""
    sma = closes.rolling(window=period, min_periods=1).mean()
    std = closes.rolling(window=period, min_periods=1).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return sma, upper, lower


def calculate_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder's smoothing, matching !rsi.

    The first `period` bars have no value yet and read as a neutral 50.
    """
    if len(closes) <= period:
        return pd.Series(50.0, index=closes.index)
    delta = closes.diff()

    def smooth(moves: pd.Series) -> pd.Series:
        seeded = moves.copy()
        seeded.iloc[:period] = np.nan
        seeded.iloc[period] = moves.iloc[1:period + 1].mean()
        return seeded.ewm(alpha=1 / period, adjust=False).mean()

    # No losses gives infinity and so 100; no movement at all gives 0/0.
    rs = smooth(delta.clip(lower=0)) / smooth(-delta.clip(upper=0))
    return (100 - 100 / (1 + rs)).fillna(50)


class ChartGenerator:
    """
    Generates stock charts as base64-encoded PNG images.
    
    Uses mplfinance for professional financial charts that:
    - Properly handle market hour gaps (no weekend/overnight jumps)
    - Support candlestick and line chart styles
    - Include volume overlay
    - Support technical indicators (SMA, Bollinger, RSI)
    """
    
    def __init__(
        self,
        theme: str = "dark",
        width: int = 800,
        height: int = 500,
        bot_name: str = "Stock Bot"
    ):
        self.theme = theme
        self.width = width
        self.height = height
        self.bot_name = bot_name
        self.dpi = 100
        self._style = create_dark_style()
    
    def generate(
        self,
        symbol: str,
        bars: list[HistoricalBar],
        period: str = "1d",
        current_price: Optional[float] = None,
        change_percent: Optional[float] = None,
        options: Optional[ChartOptions] = None,
    ) -> str:
        """
        Generate a chart and return as base64-encoded PNG.
        
        Args:
            symbol: Stock symbol (e.g., "AAPL")
            bars: Historical OHLCV data
            period: Time period label (e.g., "1d", "1m")
            current_price: Current price for title
            change_percent: Percent change for title
            options: Chart options (indicators, chart type, etc.)
        
        Returns:
            Base64-encoded PNG string for Signal attachment
        """
        if not bars:
            raise ValueError("No data to chart")
        
        if options is None:
            options = ChartOptions()
        
        # Convert bars to pandas DataFrame
        df = pd.DataFrame([
            {
                'Date': bar.timestamp,
                'Open': bar.open,
                'High': bar.high,
                'Low': bar.low,
                'Close': bar.close,
                'Volume': bar.volume,
            }
            for bar in bars
        ])
        df.set_index('Date', inplace=True)
        df.index = pd.DatetimeIndex(df.index)
        
        # Against another symbol, draw everything as percent from the start:
        # dollars and percent on two axes can't be compared.
        comparing = bool(options.comparison_bars and options.comparison_symbol)
        earlier_closes = pd.Series(options.earlier_closes, dtype=float)
        if comparing:
            base = df['Close'].iloc[0]
            prices = ['Open', 'High', 'Low', 'Close']
            df[prices] = (df[prices] / base - 1) * 100
            earlier_closes = (earlier_closes / base - 1) * 100
        
        # Build addplots for indicators
        addplots = []
        overlays = []  # Lines drawn over the price
        
        def overlay(line: pd.Series, **style):
            # Left to itself mplfinance may give a line its own scale, and then
            # where it crosses the price means nothing.
            addplots.append(mpf.make_addplot(line, secondary_y=False, **style))
            overlays.append(line)
        
        # SMA overlays
        closes = pd.Series([*earlier_closes, *df['Close']])
        for sma_period in options.sma_periods:
            sma = calculate_sma(closes, sma_period).iloc[-len(df):].set_axis(df.index)
            if sma.isna().all():  # mplfinance refuses an empty line
                continue
            color = SMA_COLORS.get(sma_period, '#AAAAAA')
            overlay(sma, color=color, width=1.2, label=f'SMA{sma_period}')
        
        # Bollinger Bands
        if options.bollinger:
            bb_mid, bb_upper, bb_lower = calculate_bollinger_bands(df['Close'])
            overlay(bb_upper, color='#666666', width=0.8, linestyle='--')
            overlay(bb_mid, color='#888888', width=0.8)
            overlay(bb_lower, color='#666666', width=0.8, linestyle='--')
        
        # RSI panel
        panel_ratios = [4, 1]  # Price, Volume
        if options.rsi:
            rsi = calculate_rsi(df['Close'])
            addplots.append(mpf.make_addplot(
                rsi,
                panel=2,
                color='#9C27B0',
                ylabel='RSI',
                ylim=(0, 100),
            ))
            # RSI overbought/oversold lines
            rsi_70 = pd.Series([70] * len(df), index=df.index)
            rsi_30 = pd.Series([30] * len(df), index=df.index)
            addplots.append(mpf.make_addplot(rsi_70, panel=2, color='#FF5252', width=0.5, linestyle='--'))
            addplots.append(mpf.make_addplot(rsi_30, panel=2, color='#69F0AE', width=0.5, linestyle='--'))
            panel_ratios = [4, 1, 1.5]  # Price, Volume, RSI
        
        # Comparison symbol overlay
        if comparing:
            comp_closes = _align(
                pd.Series(
                    [bar.close for bar in options.comparison_bars],
                    index=pd.DatetimeIndex([bar.timestamp for bar in options.comparison_bars]),
                ),
                df.index,
            )
            overlay(
                (comp_closes / comp_closes.iloc[0] - 1) * 100,
                color='#00E5FF',  # Cyan
                width=1.5,
                linestyle='--',
                label=options.comparison_symbol,
            )
        
        # Build title (will be placed above chart)
        title = self._build_title(
            symbol, current_price, change_percent, period,
            options=options
        )
        
        # Figure size - increase height if RSI panel
        fig_width = self.width / self.dpi
        fig_height = (self.height + (100 if options.rsi else 0)) / self.dpi
        
        # Chart type
        mpf_type = "candle" if options.chart_type == "candle" else "line"
        
        # Create the plot
        buf = io.BytesIO()
        
        plot_kwargs = {
            'type': mpf_type,
            'style': self._style,
            'volume': options.show_volume,
            'figsize': (fig_width, fig_height),
            'returnfig': True,
            'show_nontrading': False,
            'tight_layout': True,
            'scale_padding': {'left': 0.1, 'right': 0.8, 'top': 0.8, 'bottom': 0.5},
        }
        
        if comparing:
            plot_kwargs['ylabel'] = "% change"
        elif options.y_label:
            plot_kwargs['ylabel'] = options.y_label
            
        if options.line_color:
            plot_kwargs['linecolor'] = options.line_color
            
        if options.fill_area and mpf_type == 'line':
            # Create a fill from the bottom of the data range (or slightly lower) to the close price
            # We use the line color with alpha for the fill
            fill_color = options.line_color if options.line_color else '#00BFFF'
            
            # fill_between requires a dict or list of dicts
            # y1 is the data (Close), y2 can be a scalar (min value)
            plot_kwargs['fill_between'] = dict(
                y1=df['Close'].values,
                y2=df['Close'].min(),
                alpha=0.15,
                color=fill_color
            )
        
        if addplots:
            plot_kwargs['addplot'] = addplots
        
        if overlays:
            # mplfinance fits the axis to the price alone
            low = min(df['Low'].min(), *(line.min() for line in overlays))
            high = max(df['High'].max(), *(line.max() for line in overlays))
            pad = (high - low) * 0.05 or 1
            plot_kwargs['ylim'] = (low - pad, high + pad)
        
        if options.rsi:
            plot_kwargs['panel_ratios'] = panel_ratios
        
        import matplotlib.pyplot as plt

        # `fig` may not be bound if mpf.plot raises mid-creation. The
        # bare `finally: plt.close(fig)` form would NameError on that
        # path while a half-built figure stays in matplotlib's global
        # registry. The two-step form (init to None, close-if-bound,
        # plus close('all') sweep on the failure path) keeps the
        # process from leaking figures over time.
        fig = None
        try:
            fig, _axes = mpf.plot(df, **plot_kwargs)
            fig.suptitle(
                title,
                color='#FFFFFF',
                fontsize=12,
                fontweight='bold',
                y=1.02,
            )

            fig.text(
                0.99, 0.01,
                self.bot_name,
                ha='right', va='bottom',
                color='#444444',
                fontsize=8,
                alpha=0.7,
            )

            fig.savefig(
                buf,
                format='png',
                dpi=self.dpi,
                facecolor='#000000',
                edgecolor='none',
                bbox_inches='tight',
                pad_inches=0.1,
            )
        finally:
            if fig is not None:
                plt.close(fig)
            else:
                plt.close('all')

        buf.seek(0)
        base64_data = base64.b64encode(buf.read()).decode('utf-8')

        logger.debug(f"Generated chart for {symbol}: {len(base64_data)} bytes")

        return base64_data
    
    def _build_title(
        self,
        symbol: str,
        price: Optional[float],
        change_percent: Optional[float],
        period: str,
        options: ChartOptions
    ) -> str:
        """Build chart title string."""
        parts = [symbol.upper()]
        
        # Add comparison symbol if present
        if options.comparison_symbol:
            parts[0] = f"{symbol.upper()} vs {options.comparison_symbol.upper()}"
        
        if price is not None:
            # Use configured format
            try:
                # Handle cases where format might require float or other type
                formatted_price = options.value_format.format(price)
                parts.append(formatted_price)
            except (ValueError, TypeError):
                # Fallback
                parts.append(f"{price}")
        
        if change_percent is not None:
            sign = "+" if change_percent >= 0 else ""
            indicator = "▲" if change_percent >= 0 else "▼"
            parts.append(f"{indicator} {sign}{change_percent:.2f}%")
        
        # Period label
        period_labels = {
            "1d": "1D", "5d": "5D", "1w": "1W", "1m": "1M",
            "3m": "3M", "6m": "6M", "1y": "1Y", "ytd": "YTD",
            "5y": "5Y", "max": "MAX"
        }
        parts.append(f"({period_labels.get(period, period.upper())})")
        
        return " · ".join(parts)


def get_period_params(period: str) -> tuple[str, str]:
    """
    Convert user-friendly period to provider parameters.
    
    Returns:
        (period, interval) tuple for provider.get_historical()
    """
    return PERIOD_MAPPINGS.get(period.lower(), ("1mo", "1d"))

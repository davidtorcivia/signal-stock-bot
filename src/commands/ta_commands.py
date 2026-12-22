"""
Technical analysis commands for stock bot.

Provides: !ta, !rsi, !sma, !macd, !support
"""

from .base import BaseCommand, CommandContext, CommandResult
from ..providers import ProviderManager, ProviderError, SymbolNotFoundError

import numpy as np


def calculate_sma(closes: list, period: int) -> float:
    """Calculate Simple Moving Average."""
    if len(closes) < period:
        return None
    return sum(closes[-period:]) / period


def calculate_ema(closes: list, period: int) -> float:
    """Calculate Exponential Moving Average."""
    if len(closes) < period:
        return None
    multiplier = 2 / (period + 1)
    ema = sum(closes[:period]) / period  # Start with SMA
    for price in closes[period:]:
        ema = (price - ema) * multiplier + ema
    return ema


def calculate_rsi(closes: list, period: int = 14) -> float:
    """Calculate Relative Strength Index with Wilder's smoothing, as charting sites do."""
    if len(closes) < period + 1:
        return None
    
    gains = []
    losses = []
    for i in range(1, len(closes)):
        change = closes[i] - closes[i-1]
        if change > 0:
            gains.append(change)
            losses.append(0)
        else:
            gains.append(0)
            losses.append(abs(change))
    
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    
    if avg_loss == 0:
        return 100 if avg_gain else 50
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(closes: list) -> dict:
    """Calculate MACD (12, 26, 9)."""
    if len(closes) < 26:
        return None
    
    # Calculate EMAs
    ema12_values = []
    ema26_values = []
    
    # Initialize with SMA
    ema12 = sum(closes[:12]) / 12
    ema26 = sum(closes[:26]) / 26
    
    mult12 = 2 / 13
    mult26 = 2 / 27
    
    for i, price in enumerate(closes):
        if i >= 12:
            ema12 = (price - ema12) * mult12 + ema12
            ema12_values.append(ema12)
        if i >= 26:
            ema26 = (price - ema26) * mult26 + ema26
            ema26_values.append(ema26)
    
    if not ema26_values:
        return None
    
    # MACD line = EMA12 - EMA26
    macd_line = [ema12_values[i + 14] - ema26_values[i] for i in range(len(ema26_values))]
    
    if len(macd_line) < 9:
        return None
    
    # Signal line = 9-period EMA of MACD
    signal = sum(macd_line[:9]) / 9
    mult9 = 2 / 10
    for val in macd_line[9:]:
        signal = (val - signal) * mult9 + signal
    
    current_macd = macd_line[-1]
    histogram = current_macd - signal
    
    return {
        "macd": current_macd,
        "signal": signal,
        "histogram": histogram,
        "bullish": current_macd > signal
    }


def calculate_support_resistance(highs: list, lows: list, closes: list) -> dict:
    """Calculate support and resistance levels using pivot points."""
    if not highs or not lows or not closes:
        return None
    
    # Use typical pivot point method
    high = max(highs[-20:]) if len(highs) >= 20 else max(highs)
    low = min(lows[-20:]) if len(lows) >= 20 else min(lows)
    close = closes[-1]
    
    pivot = (high + low + close) / 3
    
    # Support levels
    s1 = (2 * pivot) - high
    s2 = pivot - (high - low)
    
    # Resistance levels
    r1 = (2 * pivot) - low
    r2 = pivot + (high - low)
    
    return {
        "pivot": pivot,
        "support": [s1, s2],
        "resistance": [r1, r2]
    }


def interpret_rsi(rsi: float) -> str:
    """Interpret RSI value."""
    if rsi >= 70:
        return "Overbought ⚠"
    elif rsi >= 60:
        return "Moderately High"
    elif rsi >= 40:
        return "Neutral"
    elif rsi >= 30:
        return "Moderately Low"
    else:
        return "Oversold ⚠"


def format_price(price: float) -> str:
    """Format price with appropriate decimals."""
    if price >= 1000:
        return f"${price:,.2f}"
    elif price >= 1:
        return f"${price:.2f}"
    else:
        return f"${price:.4f}"


def calculate_verdict(closes: list, sma20, sma50, sma200, rsi, macd) -> dict:
    """Calculate bullish/bearish score and verdict."""
    bullish_signals = 0
    total_signals = 0
    current = closes[-1]
    
    # 1. Trend (MA crossover + price position)
    if sma50 and sma200:
        total_signals += 1
        if sma50 > sma200:
            bullish_signals += 1
    
    if sma20 and sma50:
        total_signals += 1
        if current > sma20:
            bullish_signals += 1
    
    # 2. RSI (Momentum)
    if rsi:
        total_signals += 1
        if 40 <= rsi <= 60:
            bullish_signals += 0.5
        elif rsi < 30:
            bullish_signals += 1  # Oversold = buy
        elif rsi > 70:
            pass  # Overbought = sell
        else:
            bullish_signals += 0.5
    
    # 3. MACD (Trend Strength)
    if macd:
        total_signals += 1
        if macd["bullish"]:
            bullish_signals += 1
    
    # Verdict text
    ratio = 0
    if total_signals > 0:
        ratio = bullish_signals / total_signals
        
    if ratio >= 0.6:
        verdict = "BUY"
        reason = "Strong Trend" if (sma50 and sma200 and sma50 > sma200) else "Positive Momentum"
        indicator = "●"
    elif ratio <= 0.4:
        verdict = "SELL"
        reason = "Downtrend" if (sma50 and sma200 and sma50 < sma200) else "Weakness"
        indicator = "○"
    else:
        verdict = "HOLD"
        reason = "Mixed Signals"
        indicator = "◐"
        
    return {
        "verdict": verdict,
        "reason": reason,
        "indicator": indicator,
        "bullish_signals": bullish_signals,
        "total_signals": total_signals,
        "ratio": ratio
    }


class TechnicalAnalysisCommand(BaseCommand):
    """Technical analysis summary for a symbol."""
    name = "ta"
    aliases = ["technical", "analysis"]
    description = "Technical analysis summary"
    usage = "!ta AAPL [-full]"
    help_explanation = """TECHNICAL ANALYSIS (TA) looks at price patterns and indicators to forecast future price movements.

**What You Get:**
• Trend Direction: Is the stock in an uptrend or downtrend?
• RSI: Is it overbought (expensive) or oversold (cheap)?
• MACD: Is momentum building or fading?
• Support/Resistance: Key price levels to watch.

**What to Watch For:**
• BUY signals when RSI < 30 AND MACD is bullish AND price is above 50-day SMA.
• SELL signals when RSI > 70 AND MACD is bearish AND price is below 50-day SMA.
• Use -full for a complete breakdown of all indicators."""
    # Extended help for -full mode
    help_full = """!ta -full DETAILED BREAKDOWN

This gives you a comprehensive analysis with ALL indicators explained:

━━━ PRICE & TREND ━━━
• Current Price: Latest trading price.
• Trend: Based on SMA50 vs SMA200 (Golden Cross = Bullish, Death Cross = Bearish).

━━━ MOVING AVERAGES ━━━
• SMA20/50/200: Shows if price is above or below key averages.
• Percentage: How far price is from each average.
• ALL GREEN (above all SMAs) = Strong uptrend.
• ALL RED (below all SMAs) = Strong downtrend.

━━━ OSCILLATORS ━━━
• RSI(14): Momentum gauge.
  - >70: Overbought (expensive, may pullback).
  - <30: Oversold (cheap, may bounce).
  - Visual bar shows position in range.
• MACD: Trend strength and direction.
  - Line vs Signal: Crossovers are trade signals.
  - Histogram: Momentum intensity. Increasing = strengthening.

━━━ SUPPORT/RESISTANCE ━━━
• R2/R1: Resistance levels (ceilings where selling appears).
• Pivot: Central level. Above = bullish bias.
• S1/S2: Support levels (floors where buying appears).

━━━ SIGNAL ━━━
Combined verdict based on all indicators:
• BUY (3-4 bullish signals): Strong trend, consider entry.
• HOLD (2 signals): Mixed, wait for clarity.
• SELL (0-1 signals): Weak trend, consider exit."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        # Check for -help flag first
        has_help = self.has_help_flag(ctx)
        has_full = "-full" in [a.lower() for a in ctx.args]
        
        if has_help:
            if has_full:
                return CommandResult.ok(f"◈ HELP: !ta -full\n\n{self.help_full}")
            else:
                return self.get_help_result()
        
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        # Parse args for -full flag
        full_mode = has_full
        from ..utils import join_names, resolve_symbol
        names = join_names([a for a in ctx.args if not a.startswith("-")])
        symbol_arg = names[0] if names else None
        
        if not symbol_arg:
            return CommandResult.error(f"Usage: {self.usage}")
        
        symbol, _ = await resolve_symbol(symbol_arg)
        
        try:
            # Get 200 days of data for calculations
            bars = await self.providers.get_historical(symbol, "1y", "1d")
            if not bars or len(bars) < 50:
                return CommandResult.error(f"Insufficient data for {symbol}")
            
            closes = [b.close for b in bars]
            highs = [b.high for b in bars]
            lows = [b.low for b in bars]
            current = closes[-1]
            
            # Calculate indicators
            sma20 = calculate_sma(closes, 20)
            sma50 = calculate_sma(closes, 50)
            sma200 = calculate_sma(closes, 200)
            rsi = calculate_rsi(closes)
            macd = calculate_macd(closes)
            levels = calculate_support_resistance(highs, lows, closes)
            
            # Use shared logic for verdict
            analysis = calculate_verdict(closes, sma20, sma50, sma200, rsi, macd)
            bullish_signals = analysis["bullish_signals"]
            total_signals = analysis["total_signals"]
            
            # Determine trend text
            if sma50 and sma200:
                if current > sma50 > sma200:
                    trend = "▲ Bullish (above 50/200 SMA)"
                elif current < sma50 < sma200:
                    trend = "▼ Bearish (below 50/200 SMA)"
                else:
                    trend = "◇ Mixed"
            else:
                trend = "◇ Insufficient data"
            
            if full_mode:
                # FULL MODE - comprehensive analysis
                lines = [
                    f"⊞ {symbol} Full Technical Analysis",
                    "",
                    f"━━━ Price & Trend ━━━",
                    f"Current: {format_price(current)}",
                    f"Trend: {trend}",
                    "",
                    f"━━━ Moving Averages ━━━",
                ]
                
                if sma20:
                    diff = ((current - sma20) / sma20) * 100
                    arrow = "▲" if current > sma20 else "▼"
                    lines.append(f"SMA20: {format_price(sma20)} ({arrow} {diff:+.1f}%)")
                if sma50:
                    diff = ((current - sma50) / sma50) * 100
                    arrow = "▲" if current > sma50 else "▼"
                    lines.append(f"SMA50: {format_price(sma50)} ({arrow} {diff:+.1f}%)")
                if sma200:
                    diff = ((current - sma200) / sma200) * 100
                    arrow = "▲" if current > sma200 else "▼"
                    lines.append(f"SMA200: {format_price(sma200)} ({arrow} {diff:+.1f}%)")
                
                lines.append("")
                lines.append("━━━ Oscillators ━━━")
                
                if rsi:
                    bar_width = 15
                    filled = int(rsi / 100 * bar_width)
                    bar = "█" * filled + "░" * (bar_width - filled)
                    lines.append(f"RSI(14): {rsi:.1f} [{bar}]")
                    lines.append(f"  → {interpret_rsi(rsi)}")
                
                if macd:
                    macd_signal = "Bullish ▲" if macd["bullish"] else "Bearish ▼"
                    momentum = "Increasing ↑" if macd["histogram"] > 0 else "Decreasing ↓"
                    lines.append(f"MACD: {macd_signal}")
                    lines.append(f"  Line: {macd['macd']:.3f} | Signal: {macd['signal']:.3f}")
                    lines.append(f"  Histogram: {macd['histogram']:.3f} ({momentum})")
                
                if levels:
                    lines.append("")
                    lines.append("━━━ Support/Resistance ━━━")
                    lines.append(f"R2: {format_price(levels['resistance'][1])}")
                    lines.append(f"R1: {format_price(levels['resistance'][0])}")
                    lines.append(f"Pivot: {format_price(levels['pivot'])}")
                    lines.append(f"S1: {format_price(levels['support'][0])}")
                    lines.append(f"S2: {format_price(levels['support'][1])}")
                
                # Overall signal
                if total_signals > 0:
                    lines.append("")
                    lines.append("━━━ Signal ━━━")
                    lines.append(f"{analysis['indicator']} {analysis['verdict']} ({analysis['bullish_signals']}/{analysis['total_signals']} bullish)")
                
            else:
                # STANDARD MODE - brief summary
                lines = [
                    f"⊞ {symbol} Technical Analysis",
                    "",
                    f"Trend: {trend}",
                ]
                
                if rsi:
                    lines.append(f"RSI(14): {rsi:.1f} — {interpret_rsi(rsi)}")
                
                if macd:
                    macd_signal = "Bullish" if macd["bullish"] else "Bearish"
                    lines.append(f"MACD: {macd_signal} (hist: {macd['histogram']:.3f})")
                
                if levels:
                    s_str = " | ".join(format_price(s) for s in levels["support"])
                    r_str = " | ".join(format_price(r) for r in levels["resistance"])
                    lines.append("")
                    lines.append(f"Support: {s_str}")
                    lines.append(f"Resistance: {r_str}")
                
                # Overall signal
                if total_signals > 0:
                    lines.append("")
                    lines.append(f"Signal: {analysis['indicator']} {analysis['verdict']} ({analysis['bullish_signals']}/{analysis['total_signals']} bullish)")
                
                lines.append("")
                lines.append("Tip: Use !ta AAPL -full for complete analysis")
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except ProviderError as e:
            return CommandResult.error(f"Data unavailable: {e}")
        except Exception as e:
            return CommandResult.error(f"Analysis failed: {type(e).__name__}")


class TLDRCommand(BaseCommand):
    """Simple Buy/Sell/Hold verdict."""
    name = "tldr"
    aliases = []
    description = "Simple investment verdict (Buy/Sell/Hold)"
    usage = "!tldr AAPL"
    help_explanation = """A quick bottom-line recommendation based on 4 technical signals:

**How It Works:**
1. Trend: Is the 50-day SMA above the 200-day SMA? (Golden Cross = Bullish)
2. Price Position: Is the stock above its 20-day average? (Strength)
3. RSI: Is momentum not exhausted? (<70 is healthy)
4. MACD: Is the MACD line above the Signal line? (Positive momentum)

**What You Get:**
• BUY: 3-4 bullish signals. Strong trend, good entry.
• SELL: 0-1 bullish signals. Weak trend, consider exiting.
• HOLD: 2 signals. Mixed — wait for clarity.

**Limitations:** This is NOT financial advice. Always do your own research."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        from ..utils import join_names, resolve_symbol
        symbol, _ = await resolve_symbol(join_names(ctx.args)[0])
        
        try:
            # Need enough data for SMA200
            bars = await self.providers.get_historical(symbol, "1y", "1d")
            if not bars or len(bars) < 50:
                return CommandResult.error(f"Insufficient data for {symbol}")
            
            closes = [b.close for b in bars]
            
            # Calculate indicators
            sma20 = calculate_sma(closes, 20)
            sma50 = calculate_sma(closes, 50)
            sma200 = calculate_sma(closes, 200)
            rsi = calculate_rsi(closes)
            macd = calculate_macd(closes)
            
            # Get verdict
            res = calculate_verdict(closes, sma20, sma50, sma200, rsi, macd)
            
            return CommandResult.ok(
                f"{res['indicator']} {res['verdict']} {symbol}\n"
                f"Reason: {res['reason']}"
            )
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except Exception as e:
            error_name = type(e).__name__
            if "RateLimit" in error_name or "rate" in str(e).lower():
                return CommandResult.error(
                    f"Rate limited. Try again in a minute.\n"
                    f"Tip: Use !status to check provider health."
                )
            return CommandResult.error(f"TLDR failed: {error_name}")


class RSICommand(BaseCommand):
    """RSI indicator with interpretation."""
    name = "rsi"
    aliases = []
    description = "RSI indicator"
    usage = "!rsi AAPL"
    help_explanation = """The RELATIVE STRENGTH INDEX (RSI) measures how fast and how much a stock's price has changed recently.

**Reading RSI (Scale: 0-100):**
• RSI > 70 = OVERBOUGHT. The stock has risen fast. It may be "expensive" and due for a pullback.
• RSI < 30 = OVERSOLD. The stock has dropped fast. It may be "cheap" and due for a bounce.
• RSI 40-60 = NEUTRAL. No strong signal.

**Strategy Tips:**
• Don't buy just because RSI is low — check the trend first.
• Overbought doesn't mean "sell immediately" — strong stocks stay overbought.
• RSI divergence (price makes new high, RSI doesn't) is a powerful reversal signal."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        from ..utils import join_names, resolve_symbol
        symbol, _ = await resolve_symbol(join_names(ctx.args)[0])
        
        try:
            # A year, because the smoothing carries on from the first bar
            bars = await self.providers.get_historical(symbol, "1y", "1d")
            if not bars or len(bars) < 15:
                return CommandResult.error(f"Insufficient data for {symbol}")
            
            closes = [b.close for b in bars]
            rsi = calculate_rsi(closes)
            
            if rsi is None:
                return CommandResult.error(f"Cannot calculate RSI for {symbol}")
            
            # RSI interpretation
            interpretation = interpret_rsi(rsi)
            
            # Visual bar
            bar_width = 20
            filled = int(rsi / 100 * bar_width)
            bar = "█" * filled + "░" * (bar_width - filled)
            
            lines = [
                f"◈ {symbol} RSI(14)",
                "",
                f"Value: {rsi:.1f}",
                f"[{bar}]",
                f"Interpretation: {interpretation}",
                "",
                "30 = Oversold | 70 = Overbought"
            ]
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except Exception as e:
            return CommandResult.error(f"RSI calculation failed: {type(e).__name__}")


class SMACommand(BaseCommand):
    """Moving averages command."""
    name = "sma"
    aliases = ["ma", "moving"]
    description = "Simple Moving Averages"
    usage = "!sma AAPL [20 50 200]"
    help_explanation = """MOVING AVERAGES smooth out price noise to show the underlying trend.

**Common SMAs:**
• SMA20: Short-term trend (1 month).
• SMA50: Medium-term trend (2-3 months). Institutional traders watch this.
• SMA200: Long-term trend (1 year). THE most important level.

**What to Watch For:**
• Price ABOVE SMA = Bullish (uptrend).
• Price BELOW SMA = Bearish (downtrend).
• GOLDEN CROSS: SMA50 crosses above SMA200. Strong BUY signal.
• DEATH CROSS: SMA50 crosses below SMA200. Strong SELL signal.

**Pro Tip:** If price is above all 3 SMAs (20, 50, 200), the stock is in a strong uptrend."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        from ..utils import join_names, resolve_symbol
        symbol, _ = await resolve_symbol(join_names(ctx.args)[0])
        
        # Parse periods
        periods = []
        for arg in ctx.args[1:]:
            try:
                p = int(arg)
                if 1 <= p <= 500:
                    periods.append(p)
            except ValueError:
                pass
        
        if not periods:
            periods = [20, 50, 200]  # Defaults
        
        try:
            bars = await self.providers.get_historical(symbol, "1y", "1d")
            if not bars or len(bars) < max(periods):
                return CommandResult.error(f"Insufficient data for {symbol}")
            
            closes = [b.close for b in bars]
            current = closes[-1]
            
            lines = [
                f"◈ {symbol} Moving Averages",
                f"Current: {format_price(current)}",
                ""
            ]
            
            for period in sorted(periods):
                sma = calculate_sma(closes, period)
                if sma:
                    diff_pct = ((current - sma) / sma) * 100
                    arrow = "▲" if current > sma else "▼"
                    lines.append(f"SMA{period}: {format_price(sma)} ({arrow} {diff_pct:+.1f}%)")
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except Exception as e:
            return CommandResult.error(f"SMA calculation failed: {type(e).__name__}")


class MACDCommand(BaseCommand):
    """MACD indicator."""
    name = "macd"
    aliases = []
    description = "MACD indicator"
    usage = "!macd AAPL"
    help_explanation = """MACD (Moving Average Convergence Divergence) shows trend direction AND momentum strength.

**Components:**
• MACD Line: Difference between 12-day and 26-day EMAs.
• Signal Line: 9-day EMA of the MACD Line.
• Histogram: Difference between MACD and Signal. Shows momentum.

**What to Watch For:**
• MACD crosses ABOVE Signal = BUY signal. Momentum is turning positive.
• MACD crosses BELOW Signal = SELL signal. Momentum is fading.
• Histogram INCREASING = Trend is strengthening.
• Histogram DECREASING = Trend is weakening (even if still positive).

**Pro Tip:** MACD works best in trending markets. In sideways markets, expect false signals."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        from ..utils import join_names, resolve_symbol
        symbol, _ = await resolve_symbol(join_names(ctx.args)[0])
        
        try:
            bars = await self.providers.get_historical(symbol, "3mo", "1d")
            if not bars or len(bars) < 35:
                return CommandResult.error(f"Insufficient data for {symbol}")
            
            closes = [b.close for b in bars]
            macd = calculate_macd(closes)
            
            if not macd:
                return CommandResult.error(f"Cannot calculate MACD for {symbol}")
            
            signal_text = "Bullish ▲" if macd["bullish"] else "Bearish ▼"
            
            lines = [
                f"◈ {symbol} MACD (12, 26, 9)",
                "",
                f"MACD Line: {macd['macd']:.3f}",
                f"Signal Line: {macd['signal']:.3f}",
                f"Histogram: {macd['histogram']:.3f}",
                "",
                f"Signal: {signal_text}",
            ]
            
            if macd["histogram"] > 0:
                lines.append("Momentum: Increasing ↑")
            else:
                lines.append("Momentum: Decreasing ↓")
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except Exception as e:
            return CommandResult.error(f"MACD calculation failed: {type(e).__name__}")


class SupportResistanceCommand(BaseCommand):
    """Support and resistance levels."""
    name = "support"
    aliases = ["levels", "sr"]
    description = "Support/Resistance levels"
    usage = "!support AAPL"
    help_explanation = """SUPPORT & RESISTANCE are key price levels where buying/selling pressure concentrates.

**Support (S1, S2):**
• Floors where buyers step in.
• If price drops to support and bounces, it's a good entry point.
• If price BREAKS support, expect further downside.

**Resistance (R1, R2):**
• Ceilings where sellers appear.
• If price rises to resistance and stalls, expect a pullback.
• If price BREAKS resistance, expect further upside (breakout).

**Pivot Point:**
• The central level. Above pivot = bullish bias. Below = bearish bias.

**Pro Tip:** Set alerts at support/resistance levels. Breakouts and bounces are the best trading opportunities."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        from ..utils import join_names, resolve_symbol
        symbol, _ = await resolve_symbol(join_names(ctx.args)[0])
        
        try:
            bars = await self.providers.get_historical(symbol, "3mo", "1d")
            if not bars or len(bars) < 20:
                return CommandResult.error(f"Insufficient data for {symbol}")
            
            closes = [b.close for b in bars]
            highs = [b.high for b in bars]
            lows = [b.low for b in bars]
            current = closes[-1]
            
            levels = calculate_support_resistance(highs, lows, closes)
            
            if not levels:
                return CommandResult.error(f"Cannot calculate levels for {symbol}")
            
            lines = [
                f"◈ {symbol} Support/Resistance",
                f"Current: {format_price(current)}",
                "",
                f"Pivot: {format_price(levels['pivot'])}",
                "",
                "Resistance:",
                f"  R2: {format_price(levels['resistance'][1])}",
                f"  R1: {format_price(levels['resistance'][0])}",
                "",
                "Support:",
                f"  S1: {format_price(levels['support'][0])}",
                f"  S2: {format_price(levels['support'][1])}",
            ]
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except Exception as e:
            return CommandResult.error(f"Level calculation failed: {type(e).__name__}")

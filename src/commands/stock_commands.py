"""
Stock-related command implementations.
"""

import asyncio
import logging
import re
import textwrap
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from .base import BaseCommand, CommandContext, CommandResult
from ..providers import ProviderManager, SymbolNotFoundError, ProviderError

logger = logging.getLogger(__name__)


# Eastern Time zone for US market hours
ET = ZoneInfo("America/New_York")


class Symbols:
    """
    Unicode symbols for polished output.
    
    Options for esoteric unicode instead of emojis:
    
    ARROWS:
        ▲ ▼  (triangles - clean, minimal)
        △ ▽  (outline triangles)
        ↑ ↓  (simple arrows)
        ⬆ ⬇  (bold arrows)
        ⇧ ⇩  (shift-style arrows)
        
    INDICATORS:
        ● ○  (filled/empty circles)
        ◆ ◇  (diamonds)
        ■ □  (squares)
        ★ ☆  (stars)
        
    CURRENCY:
        ◈ ◉  (fancy circles)
        ❖ ✦  (decorative)
        ⬢ ⬡  (hexagons)
        
    CURRENT SELECTION (esoteric unicode):
    """
    # Price/Value indicators
    PRICE = "◈"      # Diamond in circle - for price
    UP = "▲"         # Up triangle - for positive change
    DOWN = "▼"       # Down triangle - for negative change
    NEUTRAL = "◆"    # Diamond - for no change
    
    # Status indicators
    VOLUME = "⊡"     # Squared plus - for volume
    TIME = "◷"       # Clock face - for timestamp
    BULL = "●"       # Filled circle - bullish/positive
    BEAR = "○"       # Empty circle - bearish/negative
    
    # Multi-quote indicators
    GREEN = "▲"      # Up - for positive
    RED = "▼"        # Down - for negative  
    GRAY = "◇"       # Diamond outline - for not found
    
    # Separators
    DOT = "·"        # Middle dot separator
    DASH = "─"       # Horizontal line


def get_timestamp() -> str:
    """Get current timestamp in ET timezone with market-appropriate format."""
    now = datetime.now(ET)
    # Format: "3:45 PM ET" or "10:30 AM ET"
    # Use %I (12-hour with leading zero) and manually strip the leading zero
    # This is cross-platform (%-I is Unix-only, %#I is Windows-only)
    hour = now.strftime("%I").lstrip("0") or "12"  # Handle midnight edge case
    return f"{hour}:{now.strftime('%M %p')} ET"


def _clock(when: datetime) -> str:
    """`4:00 PM ET`, with the day in front when it isn't today."""
    when = when.astimezone(ET)
    clock = f"{when.strftime('%I').lstrip('0')}:{when.strftime('%M %p')} ET"
    if when.date() == datetime.now(ET).date():
        return clock
    return f"{when.strftime('%a %b')} {when.day}, {clock}"


def quote_time_line(quotes) -> str:
    """When these prices traded, or when we looked if that isn't known."""
    stamps = {
        _clock(q.market_time) if q.market_time else None for q in quotes
    }
    if len(stamps) == 1 and None not in stamps:
        return f"{Symbols.TIME} as of {stamps.pop()}"
    return f"{Symbols.TIME} checked {get_timestamp()}"


def extended_line(quote) -> Optional[str]:
    """The pre-market or after-hours price, or a note that trading is shut."""
    if quote.extended_price is not None:
        pct = quote.extended_change_percent or 0.0
        return (
            f"{quote.extended_label}: {format_price(quote.extended_price)} "
            f"({pct:+.2f}%)"
        )
    if quote.market_state in ("pre", "post", "closed"):
        return "Market closed"
    return None


# Valid symbol pattern: alphanumeric, dots, hyphens, carets (for indices), = (for futures/currencies)
# Examples: AAPL, BRK.B, BTC-USD, ^GSPC, GC=F, EURUSD=X, DX-Y.NYB
SYMBOL_PATTERN = re.compile(r'^[\^]?[A-Z0-9]{1,10}(?:[.\-=][A-Z0-9]{1,5}){0,2}$', re.IGNORECASE)


def validate_symbol(symbol: str) -> tuple[bool, str]:
    """
    Validate and sanitize a stock symbol.
    Returns (is_valid, sanitized_symbol or error_message).
    """
    symbol = symbol.strip().upper()
    
    if not symbol:
        return False, "Empty symbol"
    
    if len(symbol) > 15:
        return False, f"Symbol too long: {symbol[:10]}..."
    
    if not SYMBOL_PATTERN.match(symbol):
        return False, f"Invalid symbol format: {symbol}"
    
    return True, symbol


def format_number(n: Optional[float | int], prefix: str = "") -> str:
    """Format large numbers with K/M/B/T suffixes"""
    if n is None:
        return "N/A"
    
    abs_n = abs(n)
    if abs_n >= 1_000_000_000_000:
        return f"{prefix}{n/1_000_000_000_000:.2f}T"
    if abs_n >= 1_000_000_000:
        return f"{prefix}{n/1_000_000_000:.2f}B"
    if abs_n >= 1_000_000:
        return f"{prefix}{n/1_000_000:.2f}M"
    if abs_n >= 1_000:
        return f"{prefix}{n/1_000:.2f}K"
    if isinstance(n, float):
        return f"{prefix}{n:.2f}"
    return f"{prefix}{n}"


def format_change(change: float, pct: float) -> str:
    """Format price change with unicode indicator"""
    arrow = Symbols.UP if change >= 0 else Symbols.DOWN
    sign = "+" if change >= 0 else ""
    return f"{arrow} {sign}{change:.2f} ({sign}{pct:.2f}% 1d)"


def format_price(price: float) -> str:
    """Format price with appropriate decimal places"""
    if price >= 1000:
        return f"${price:,.2f}"
    elif price >= 1:
        return f"${price:.2f}"
    else:
        return f"${price:.4f}"


class PriceCommand(BaseCommand):
    name = "price"
    aliases = ["p", "pr", "$"]
    description = "Get real-time stock price"
    usage = "!price AAPL [MSFT GOOGL]"
    help_explanation = """Shows the current trading price and daily change for one or more stocks.

**What You See:**
• Current Price: The last traded price.
• Change: How much the price moved today ($ and %).
• Volume: Number of shares traded. High volume = high interest.
• After hours / Pre-market: The latest trade outside 9:30-4:00 ET, when there is one.

**Pro Tips:**
• Green (▲) means the stock is up today.
• Red (▼) means the stock is down today.
• Use smart names: "!price apple" or "!price gold" works!"""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(
                f"Usage: {self.usage}\n"
                f"› Tip: You can also just type $AAPL in any message"
            )
        
        # Import symbol resolver
        from ..utils import join_names, resolve_symbol
        
        # Resolve and validate symbols
        symbols = []
        resolved_names = {}  # Track what was resolved
        words = join_names(ctx.args)[:10]  # Limit to 10
        for resolved, name in await asyncio.gather(*map(resolve_symbol, words)):
            valid, result = validate_symbol(resolved)
            if valid and result not in symbols:
                symbols.append(result)
                if name:
                    resolved_names[result] = name
        
        if not symbols:
            return CommandResult.error(
                f"No valid symbols provided.\n"
                f"Valid formats: AAPL, apple, btc, BTC-USD, ^GSPC"
            )
        
        try:
            if len(symbols) == 1:
                quote = await self.providers.get_quote(symbols[0])
                name_display = f"{quote.name} ({quote.symbol})" if quote.name else quote.symbol
                
                lines = [
                    name_display,
                    f"{Symbols.PRICE} {format_price(quote.price)}",
                    format_change(quote.change, quote.change_percent),
                    f"{Symbols.VOLUME} Vol: {format_number(quote.volume)}",
                    quote_time_line([quote]),
                    extended_line(quote),
                ]
                return CommandResult.ok("\n".join(filter(None, lines)))
            else:
                quotes = await self.providers.get_quotes(symbols)
                if not quotes:
                    return CommandResult.error("No quotes found")
                
                lines = []
                for symbol in symbols:
                    if symbol in quotes:
                        q = quotes[symbol]
                        sign = "+" if q.change >= 0 else ""
                        indicator = Symbols.GREEN if q.change >= 0 else Symbols.RED
                        lines.append(
                            f"{indicator} {q.symbol}: {format_price(q.price)} "
                            f"({sign}{q.change_percent:.2f}% 1d)"
                        )
                        extended = extended_line(q)
                        if extended:
                            lines[-1] += f" {Symbols.DOT} {extended}"
                    else:
                        lines.append(f"{Symbols.GRAY} {symbol}: Not found")
                
                shown = [quotes[s] for s in symbols if s in quotes]
                lines.append(f"\n{quote_time_line(shown)}")
                return CommandResult.ok("\n".join(lines))
                
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbols[0]}")
        except ProviderError as e:
            return CommandResult.error(f"Data unavailable: {e}")


class QuoteCommand(BaseCommand):
    name = "quote"
    aliases = ["q", "detail"]
    description = "Get detailed stock quote"
    usage = "!quote AAPL"
    help_explanation = """A detailed market snapshot with more context than !price.

**What You See:**
• Open: Price at market open (9:30 AM ET).
• High/Low: Today's trading range.
• Previous Close: Yesterday's closing price.
• Volume: Shares traded today.
• Market Cap: Total company value (shares × price).

**What It Tells You:**
• If High/Low range is wide, it's a volatile day.
• If Volume is much higher than average, something is happening.
• Market Cap helps compare companies by size."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        # Resolve symbol (e.g., "apple" → "AAPL")
        from ..utils import join_names, resolve_symbol
        symbol, resolved_name = await resolve_symbol(join_names(ctx.args)[0])
        
        try:
            quote = await self.providers.get_quote(symbol)
            name_display = quote.name or resolved_name or symbol
            
            lines = [
                f"⊞ {name_display} ({quote.symbol})",
                "",
                f"Price: {format_price(quote.price)}",
                format_change(quote.change, quote.change_percent),
                "",
            ]
            
            if quote.open is not None:
                lines.append(f"Open: {format_price(quote.open)}")
            if quote.high is not None:
                lines.append(f"High: {format_price(quote.high)}")
            if quote.low is not None:
                lines.append(f"Low: {format_price(quote.low)}")
            if quote.prev_close is not None:
                lines.append(f"Prev Close: {format_price(quote.prev_close)}")
            
            lines.append(f"Volume: {format_number(quote.volume)}")
            
            if quote.market_cap:
                lines.append(f"Market Cap: {format_number(quote.market_cap, '$')}")
            
            lines.append(quote_time_line([quote]))
            extended = extended_line(quote)
            if extended:
                lines.append(extended)
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except ProviderError as e:
            return CommandResult.error(f"Data unavailable: {e}")


class FundamentalsCommand(BaseCommand):
    name = "info"
    aliases = ["i", "fundamentals", "fund"]
    description = "Get company fundamentals"
    usage = "!info AAPL"
    help_explanation = """Fundamental data about the company's financial health.

**Key Metrics:**
• P/E Ratio: Price ÷ Earnings. Lower = cheaper relative to profits.
  - Under 15: Possibly undervalued.
  - Over 30: Expensive, or high growth expected.
• EPS: Earnings Per Share. How much profit per share.
• Dividend Yield: Annual dividend ÷ stock price. Income investors love this.
• 52-Week High/Low: Shows how the stock has traded over the past year.

**What to Watch For:**
• A stock near its 52-week low may be oversold (or in trouble).
• A stock near its 52-week high is showing strength (or may be overbought)."""
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        from ..utils import join_names, resolve_symbol
        symbol, _ = await resolve_symbol(join_names(ctx.args)[0])
        
        try:
            fund = await self.providers.get_fundamentals(symbol)
            
            lines = [
                f"⊟ {fund.name} ({fund.symbol})",
                "",
            ]
            
            if fund.sector:
                lines.append(f"Sector: {fund.sector}")
            if fund.industry:
                lines.append(f"Industry: {fund.industry}")
            
            lines.append("")
            
            if fund.pe_ratio is not None:
                lines.append(f"P/E Ratio: {fund.pe_ratio:.2f}")
            else:
                lines.append("P/E Ratio: N/A")
            
            if fund.eps is not None:
                lines.append(f"EPS: ${fund.eps:.2f}")
            else:
                lines.append("EPS: N/A")
            
            if fund.market_cap:
                lines.append(f"Market Cap: {format_number(fund.market_cap, '$')}")
            
            if fund.dividend_yield is not None:
                lines.append(f"Dividend Yield: {fund.dividend_yield*100:.2f}%")
            
            if fund.fifty_two_week_high or fund.fifty_two_week_low:
                lines.append("")
                if fund.fifty_two_week_high:
                    lines.append(f"52W High: {format_price(fund.fifty_two_week_high)}")
                if fund.fifty_two_week_low:
                    lines.append(f"52W Low: {format_price(fund.fifty_two_week_low)}")
            
            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except ProviderError as e:
            return CommandResult.error(f"Data unavailable: {e}")


class MarketCommand(BaseCommand):
    name = "market"
    aliases = ["m", "indices"]
    description = "Get major market indices"
    usage = "!market"
    help_explanation = "Shows an overview of major US indices (S&P 500, Dow, Nasdaq) and the VIX (Volatility Index)."
    
    INDICES = {
        "^GSPC": "S&P 500",
        "^DJI": "Dow Jones",
        "^IXIC": "Nasdaq",
        "^RUT": "Russell 2000",
        "^VIX": "VIX",
    }
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        try:
            quotes = await self.providers.get_quotes(list(self.INDICES.keys()))
            
            lines = ["⊞ Market Overview", ""]
            
            for symbol, name in self.INDICES.items():
                if symbol in quotes:
                    q = quotes[symbol]
                    indicator = "●" if q.change >= 0 else "○"
                    sign = "+" if q.change >= 0 else ""
                    
                    # VIX is typically displayed differently
                    if symbol == "^VIX":
                        lines.append(f"⚡ {name}: {q.price:.2f} ({sign}{q.change_percent:.2f}% 1d)")
                    else:
                        lines.append(f"{indicator} {name}: {q.price:,.2f} ({sign}{q.change_percent:.2f}% 1d)")
                else:
                    lines.append(f"◇ {name}: N/A")
            
            return CommandResult.ok("\n".join(lines))
            
        except ProviderError as e:
            return CommandResult.error(f"Market data unavailable: {e}")


class HelpCommand(BaseCommand):
    name = "help"
    aliases = ["h", "?", "commands"]
    description = "Show available commands"
    usage = "!help [topic | command | question]"

    # (word for `!help <word>`, title, commands), in display order. Commands
    # listed nowhere show under "Other".
    CATEGORIES: list[tuple[str, str, list[str]]] = [
        ("markets", "Markets", [
            "price", "quote", "info", "market", "crypto", "forex", "future",
            "status",
        ]),
        ("research", "Research", [
            "news", "earnings", "dividend", "rating", "insider", "short", "corr",
        ]),
        ("charts", "Charts & TA", [
            "chart", "ta", "tldr", "rsi", "sma", "macd", "support",
        ]),
        ("options", "Options", ["option", "chain", "skew", "flow", "rvol"]),
        ("macro", "Macro", ["economy", "credit", "pricedin", "kalshi"]),
        ("games", "Games", [
            "predict", "predictions", "resolve", "leaderboard",
            "portfolio", "pnl", "trades", "tip",
        ]),
        ("woo", "Woo", ["tarot", "iching", "numerology"]),
        ("personal", "Personal", ["name", "watch", "alert", "ask"]),
    ]

    # What a bare `!help` suggests: (command it needs, what to type).
    EXAMPLES = [
        ("price", "$AAPL"),
        ("chart", "!chart TSLA 1y"),
        ("predict", "!predict AAPL above $200 by June 1"),
        ("alert", "!alert AAPL above 200"),
        ("tarot", "!tarot should I sell?"),
        ("name", "!name Dave"),
    ]

    # A chat with no more commands than this gets the list straight away.
    SHORT_LIST = 8

    def __init__(
        self,
        commands: list[BaseCommand],
        bot_name: str = "Stock Bot",
        llm_client=None,
    ):
        self._commands = {cmd.name: cmd for cmd in commands}
        self.bot_name = bot_name
        self.llm = llm_client

    def _visible_commands(self, policy) -> dict[str, BaseCommand]:
        """Filter the registry by the chat's command policy.

        Without a policy (e.g. internal tests, fully open default), all
        commands are visible. With a policy, denied commands are dropped.
        """
        if policy is None:
            return dict(self._commands)
        return {
            name: cmd
            for name, cmd in self._commands.items()
            if policy.allows_command(name)
        }

    async def execute(self, ctx: CommandContext) -> CommandResult:
        visible = self._visible_commands(ctx.policy)

        if not ctx.args:
            return self._render_overview(ctx, visible)

        # Single-token arg that matches a visible command → detailed help.
        # A topic beats an alias, so "macro" is the topic, not !economy.
        if len(ctx.args) == 1:
            cmd_name = ctx.args[0].lower().lstrip("!")
            if cmd_name not in self._commands:
                topic = self._render_topic(visible, cmd_name)
                if topic is not None:
                    return topic
            for cmd in visible.values():
                if cmd.matches(cmd_name):
                    aliases = (
                        f"\nAliases: {', '.join(cmd.aliases)}"
                        if cmd.aliases else ""
                    )
                    explanation = (
                        f"{cmd.help_explanation}\n\n"
                        if cmd.help_explanation != BaseCommand.help_explanation
                        else ""
                    )
                    return CommandResult.ok(
                        f"⌘ !{cmd.name}{aliases}\n\n"
                        f"{cmd.description}\n\n"
                        f"{explanation}"
                        f"Usage: {cmd.usage}"
                    )
            # Single-token arg that names a known-but-denied command
            if cmd_name in self._commands:
                return CommandResult.error(
                    f"!{cmd_name} isn't available in this chat. "
                    f"Try !help to see what is."
                )

        # Anything else — multi-word, or a single word that doesn't match a
        # command — is treated as a natural-language help question. Route
        # to the LLM if available; otherwise nudge the user toward !help.
        return await self._answer_question(visible, " ".join(ctx.args))

    @staticmethod
    def _talk_line(ctx: CommandContext, bot_name: str) -> str:
        """How to talk to the bot, in chats where talking to it works."""
        if not getattr(ctx.policy, "llm_intent", False):
            return ""
        if not ctx.is_group:
            return "Just talk to me, no commands needed.\n\n"
        return (
            f"Just talk to me: \"{bot_name}, how's NVDA doing?\" or reply to "
            f"one of my messages.\n\n"
        )

    def _buckets(self, visible: dict) -> list[tuple[str, str, list[BaseCommand]]]:
        """(word, title, commands) for every topic with something to show."""
        out, seen = [], set()
        for word, title, names in self.CATEGORIES:
            out.append((word, title, [visible[n] for n in names if n in visible]))
            seen.update(names)
        out.append(("other", "Other", [c for n, c in visible.items() if n not in seen]))
        return [bucket for bucket in out if bucket[2]]

    @staticmethod
    def _command_line(cmd: BaseCommand) -> str:
        # Some descriptions run on for the model's benefit; one line will do.
        first = re.split(r"(?<=[.:])\s|\s\(", cmd.description)[0].rstrip(".:")
        return f"  !{cmd.name} — {textwrap.shorten(first, 64, placeholder='…')}"

    def _render_topic(self, visible: dict, word: str) -> Optional[CommandResult]:
        """`!help charts` or `!help all`. None when `word` isn't a topic."""
        if word not in ("all", "other", *(c[0] for c in self.CATEGORIES)):
            return None
        chosen = [b for b in self._buckets(visible) if word in ("all", b[0])]
        if not chosen:
            return CommandResult.error(
                "Nothing under that in this chat. Try !help to see what is."
            )
        lines = []
        for _, title, commands in chosen:
            lines += [f"› {title}", *map(self._command_line, commands), ""]
        lines.append("!help <command> shows how to use one.")
        return CommandResult.ok("\n".join(lines))

    def _render_overview(
        self, ctx: CommandContext, visible: dict[str, BaseCommand],
    ) -> CommandResult:
        """A few things to try, and the topics to look under for the rest."""
        bot_name = getattr(ctx.bot, "display_name", None) or self.bot_name
        intro = f"⌘ {bot_name}\n\n{self._talk_line(ctx, bot_name)}"
        if not visible:
            return CommandResult.ok(f"{intro}No commands available in this chat.")
        if len(visible) <= self.SHORT_LIST:
            lines = [self._command_line(c) for _, _, cs in self._buckets(visible) for c in cs]
            return CommandResult.ok(
                f"{intro}Commands here:\n" + "\n".join(lines)
                + "\n\n!help <command> shows how to use one."
            )
        examples = [f"  {text}" for name, text in self.EXAMPLES if name in visible]
        tries = "Try:\n" + "\n".join(examples) + "\n\n" if examples else ""
        topics = ", ".join(word for word, _, _ in self._buckets(visible))
        return CommandResult.ok(f"{intro}{tries}More: !help {topics}, or all")

    async def _answer_question(
        self,
        visible: dict[str, BaseCommand],
        question: str,
    ) -> CommandResult:
        """LLM-backed natural-language help. Falls back when LLM is off."""
        if self.llm is None:
            return CommandResult.error(
                f"I don't recognize that. Try !help to see what's available."
            )
        try:
            ready = self.llm.status().get("ready")
        except Exception:
            ready = False
        if not ready:
            return CommandResult.error(
                f"I don't recognize that. Try !help to see what's available."
            )

        catalog_lines = []
        for cmd in visible.values():
            aliases = f" (also: {', '.join('!' + a for a in cmd.aliases)})" if cmd.aliases else ""
            catalog_lines.append(
                f"- !{cmd.name}{aliases} — {cmd.description}\n  usage: {cmd.usage}"
            )
        catalog = "\n".join(catalog_lines)

        system_prompt = (
            f"You are the help assistant for {self.bot_name}, a Signal chat bot.\n"
            f"The user is asking a question about how to use the bot.\n\n"
            f"Rules:\n"
            f"- ONLY recommend commands from the catalog below. They are the "
            f"  ones permitted in this specific chat — do not invent or "
            f"  reference commands outside this list.\n"
            f"- If no listed command fits, say so plainly and suggest the "
            f"  closest alternative or ask a clarifying question.\n"
            f"- Be brief: this is a phone group chat. 1–3 short sentences. "
            f"  Show the exact command syntax inline (e.g. `!price AAPL`).\n"
            f"- No preamble, no restating the question.\n\n"
            f"Available commands in this chat:\n{catalog}"
        )
        try:
            answer = await self.llm.chat(
                user_message=question,
                system_override=system_prompt,
            )
            answer = (answer or "").strip()
            if answer:
                return CommandResult.ok(answer)
        except Exception as e:
            logger.warning(f"help: LLM answer failed: {e}")
        return CommandResult.error(
            f"I don't recognize that. Try !help to see what's available."
        )


class StatusCommand(BaseCommand):
    name = "status"
    aliases = ["providers", "health"]
    description = "Show provider status"
    usage = "!status"
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        status = self.providers.get_status()
        health = await self.providers.health_check()
        
        lines = ["⚙ Provider Status", ""]
        
        for name, info in status.items():
            healthy = health.get(name, False)
            health_indicator = "◆" if healthy else "◇"
            
            if info["rate_limited"]:
                remaining = info["rate_limit_remaining_seconds"]
                lines.append(f"{health_indicator} {name}: ↻ Rate limited ({remaining}s)")
            else:
                lines.append(f"{health_indicator} {name}: Ready")
        
        return CommandResult.ok("\n".join(lines))


class CryptoCommand(BaseCommand):
    """Command for quick crypto overview"""
    name = "crypto"
    aliases = ["c", "coins"]
    description = "Get top cryptocurrency prices"
    usage = "!crypto"
    
    # Top cryptos by market cap
    CRYPTO_SYMBOLS = {
        "BTC-USD": "Bitcoin",
        "ETH-USD": "Ethereum",
        "SOL-USD": "Solana",
        "XRP-USD": "XRP",
        "DOGE-USD": "Dogecoin",
    }
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        try:
            quotes = await self.providers.get_quotes(list(self.CRYPTO_SYMBOLS.keys()))
            
            lines = ["◎ Crypto Overview", ""]
            
            for symbol, name in self.CRYPTO_SYMBOLS.items():
                if symbol in quotes:
                    q = quotes[symbol]
                    indicator = "●" if q.change >= 0 else "○"
                    sign = "+" if q.change >= 0 else ""
                    lines.append(
                        f"{indicator} {name}: {format_price(q.price)} "
                        f"({sign}{q.change_percent:.2f}% 1d)"
                    )
                else:
                    lines.append(f"◇ {name}: N/A")
            
            return CommandResult.ok("\n".join(lines))
            
        except ProviderError as e:
            return CommandResult.error(f"Crypto data unavailable: {e}")


class OptionCommand(BaseCommand):
    """Command for options quotes"""
    name = "option"
    aliases = ["opt", "o"]
    description = "Get option quote"
    usage = "!opt TSLA230120C00150000  (or: !opt AAPL 175C 2026-06-20)"
    help_explanation = (
        "Quote a specific options contract. Accepts either the canonical "
        "OCC symbol (e.g. AAPL250620C00175000) or a friendly form like "
        "`AAPL 175C 2026-06-20`. Returns premium, IV, delta, volume, and "
        "open interest. Use `!chain <ticker>` to discover contracts."
    )

    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager

    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(
                f"Usage: {self.usage}\n"
                "Provide the OCC symbol or a friendly form like "
                "'AAPL 175C 2026-06-20'."
            )

        # Accept both canonical OCC and the loose friendly forms the
        # users type in chat. `normalize_contract` is the same parser
        # the LLM tool uses, so the surface is consistent.
        raw_arg = " ".join(ctx.args).strip()
        try:
            from ..options_symbols import normalize_contract
            symbol = normalize_contract(raw_arg)
        except ValueError as e:
            return CommandResult.error(
                f"Couldn't parse contract: {e}"
            )

        try:
            q = await self.providers.get_option_quote(symbol)
            
            lines = [
                f"⊡ {q.symbol}",
                f"{q.type.capitalize()} on {q.underlying}",
                f"Strike: ${q.strike:.2f} | Exp: {q.expiration.strftime('%Y-%m-%d')}",
                "",
                f"Price: {format_price(q.price)}",
                f"{format_change(q.change, q.change_percent)}",
                f"Vol: {q.volume} | OI: {q.open_interest}",
                "",
            ]
            
            if q.greeks:
                g = q.greeks
                lines.append(f"Delta: {g.get('delta', 'N/A')}")
                # Add other greeks if desired
            
            if q.implied_volatility:
                lines.append(f"IV: {q.implied_volatility:.2f}")

            return CommandResult.ok("\n".join(lines))
            
        except SymbolNotFoundError:
             return CommandResult.error(f"Option not found: {symbol}")
        except ProviderError as e:
            return CommandResult.error(f"Option data unavailable: {e}")


class ChainCommand(BaseCommand):
    """List the options chain for an underlying ticker."""
    name = "chain"
    aliases = ["chains"]
    description = "List options contracts for an underlying"
    usage = "!chain AAPL [2026-06-20]"
    help_explanation = (
        "Lists the calls and puts nearest the current price, for the next "
        "expiry or the ISO date you pass. Use !opt <OCC> to quote a "
        "specific contract."
    )

    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager

    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(
                f"Usage: {self.usage}\n"
                "Provide an underlying ticker and an optional ISO "
                "expiration date (YYYY-MM-DD)."
            )
        underlying = ctx.args[0].upper()
        expiration: Optional[str] = None
        if len(ctx.args) > 1:
            expiration = ctx.args[1].strip()
        try:
            chain = await self.providers.get_options_chain(
                underlying, expiration=expiration, limit=100,
            )
        except SymbolNotFoundError:
            return CommandResult.error(f"No chain found for {underlying}.")
        except ProviderError as e:
            return CommandResult.error(f"Chain unavailable: {e}")
        except NotImplementedError:
            return CommandResult.error(
                "No provider supports options chains in this deploy."
            )
        if not chain:
            exp_part = f" expiring {expiration}" if expiration else ""
            return CommandResult.ok(
                f"No contracts found for {underlying}{exp_part}."
            )
        if expiration is None:
            front = min(q.expiration for q in chain)
            chain = [q for q in chain if q.expiration == front]
        try:
            spot = (await self.providers.get_quote(underlying)).price
            spot_part = f", {underlying} at {format_price(spot)}"
        except Exception:
            strikes = sorted(q.strike for q in chain)
            spot = strikes[len(strikes) // 2]
            spot_part = ""
        # Cap the chat output, per side so puts aren't crowded out — the LLM
        # tool variant returns more.
        rows = []
        for otype in ("call", "put"):
            side = [q for q in chain if q.type == otype]
            side.sort(key=lambda q: abs(q.strike - spot))
            rows += sorted(side[:12], key=lambda q: q.strike)
        lines = [
            f"⊡ {underlying} options{spot_part} "
            f"({len(rows)}/{len(chain)} shown)"
        ]
        for q in rows:
            otype = (q.type or "?").upper()[:1]
            exp = q.expiration.strftime("%Y-%m-%d") if q.expiration else "?"
            iv_part = (
                f"  IV={q.implied_volatility:.2f}"
                if q.implied_volatility else ""
            )
            lines.append(
                f"  {otype} ${q.strike:>7.2f}  {exp}  "
                f"prem=${q.price:.2f}  vol={q.volume} oi={q.open_interest}"
                f"{iv_part}"
            )
        if len(chain) > len(rows):
            lines.append(f"  …+{len(chain) - len(rows)} more")
        return CommandResult.ok("\n".join(lines))


class FuturesCommand(BaseCommand):
    """Command for futures quotes"""
    name = "future"
    aliases = ["fut", "f"]
    description = "Get futures quote"
    usage = "!future ES"
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager

    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        symbol = ctx.args[0].upper()
        
        try:
            q = await self.providers.get_future_quote(symbol)
            
            indicator = "▼"
            sign = ""
            if q.change >= 0:
                indicator = "▲"
                sign = "+"
            
            lines = [
                f"⊠ {q.symbol}",
                f"{indicator} {format_price(q.price)}",
                f"{sign}{q.change:.2f} ({sign}{q.change_percent:.2f}% 1d)",
                f"Vol: {format_number(q.volume)}"
            ]
            return CommandResult.ok("\n".join(lines))
        except SymbolNotFoundError:
             return CommandResult.error(f"Future not found: {symbol}")
        except ProviderError as e:
             return CommandResult.error(f"Futures data unavailable: {e}")


class ForexCommand(BaseCommand):
    """Command for forex rates"""
    name = "forex"
    aliases = ["fx", "curr"]
    description = "Get forex rate"
    usage = "!fx EUR/USD"
    
    def __init__(self, provider_manager: ProviderManager):
        self.providers = provider_manager

    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        symbol = ctx.args[0].upper()
        
        try:
            q = await self.providers.get_forex_quote(symbol)
            
            lines = [
                f"⇆ {q.symbol}",
                f"{format_price(q.rate)}",
                f"{format_change(q.change, q.change_percent)}"
            ]
            return CommandResult.ok("\n".join(lines))
        except SymbolNotFoundError:
             return CommandResult.error(f"Pair not found: {symbol}")
        except ProviderError as e:
             return CommandResult.error(f"Forex data unavailable: {e}")


# Educational explanations for economic indicators
ECONOMY_EXPLANATIONS = {
    # Inflation
    "CPI": (
        "Consumer Price Index (CPI)",
        "Measures the average change in prices paid by consumers for a basket of goods/services.\n"
        "• **High CPI:** Inflation is rising; purchasing power is falling.\n"
        "• **Impact:** Fed raises rates to cool inflation, which can hurt stocks."
    ),
    "CORECPI": (
        "Core CPI",
        "CPI excluding volatile food and energy prices.\n"
        "• **Why it matters:** The Fed prefers this as a truer measure of inflation trends."
    ),
    "PCE": (
        "PCE Price Index",
        "Personal Consumption Expenditures. The Fed's *favorite* inflation gauge.\n"
        "• **Vs CPI:** Tracks what people *actually* buy (substitution), not just a fixed basket."
    ),
    "INFLATION": (
        "10-Year Breakeven Inflation Rate",
        "What the market expects inflation to average over the next 10 years.\n"
        "• **Derived from:** Yield difference between Treasury Bonds and TIPS."
    ),
    
    # Employment
    "UNEMPLOYMENT": (
        "Unemployment Rate",
        "Percentage of the labor force that is jobless and looking for work.\n"
        "• **Low:** Strong economy, but risks wage inflation.\n"
        "• **High:** Recession signal; Fed may cut rates to stimulate."
    ),
    "JOBS": (
        "Nonfarm Payrolls (Jobs)",
        "Number of jobs added (or lost) in the US economy last month, excluding farm workers.\n"
        "• **Key Report:** Released first Friday of the month. Massive market mover."
    ),
    "JOBLESS": (
        "Initial Jobless Claims",
        "Number of people filing for unemployment benefits for the first time *last week*.\n"
        "• **Frequency:** Weekly (leading indicator).\n"
        "• **Rising:** Layoffs are starting; economy likely cooling."
    ),
    "LABORFORCE": (
        "Labor Force Participation Rate",
        "Percentage of working-age population that is working or looking for work.\n"
        "• **Gwth:** More workers = higher potential GDP."
    ),

    # Growth / GDP
    "GDP": (
        "Gross Domestic Product (GDP)",
        "Total market value of all finished goods and services produced within the US.\n"
        "• **The Scorecard:** The ultimate measure of economic size and health."
    ),
    "REALGDP": (
        "Real GDP",
        "GDP adjusted for inflation.\n"
        "• **Why:** If GDP is up 5% but inflation is 6%, the economy actually shrank. Real GDP reveals this."
    ),
    "GDPGROWTH": (
        "Real GDP Growth Rate",
        "Annualized percentage change in Real GDP from the previous quarter.\n"
        "• **> 3%:** Strong growth.\n"
        "• **Negative:** Contraction. Two negative quarters ≈ Recession."
    ),

    # Rates
    "FEDFUNDS": (
        "Federal Funds Rate",
        "The interest rate banks charge each other for overnight loans. Set by the Fed.\n"
        "• **The Base Rate:** This drives *everything*—mortgages, savings, credit cards."
    ),
    "10Y": (
        "10-Year Treasury Yield",
        "The yield on the benchmark US government bond.\n"
        "• **The Gravity:** Higher yields pull money out of stocks (especially tech). Tracks growth/inflation outlook."
    ),
    "MORTGAGE": (
        "30-Year Fixed Mortgage Rate",
        "Average interest rate for a 30-year fixed home loan.\n"
        "• **Housing Impact:** High rates crush affordability and cool the housing market."
    ),

    # Fiscal
    "DEBT": (
        "Federal Public Debt",
        "Total amount of money the US government owes to creditors.\n"
        "• **Trend:** Always up. Concerns arise if it grows significantly faster than GDP."
    ),
    "DEFICIT": (
        "Federal Budget Deficit",
        "The difference between what the US Govt spent vs. earned (taxes) in a year.\n"
        "• **Deficit:** Spending > Revenue (needs borrowing).\n"
        "• **Surplus:** Revenue > Spending (pays down debt)."
    ),

    # Other
    "RETAIL": (
        "Retail Sales",
        "Total sales at retail stores and food services.\n"
        "• **Consumer Health:** Consumer spending is ~70% of US GDP. If this drops, recession looms."
    ),
    "CONSUMER": (
        "Consumer Sentiment (UMich)",
        "Survey of how optimistic consumers feel about their finances and the economy.\n"
        "• **Predictive:** Optimistic people spend money; pessimistic people save."
    ),
    "HOUSING": (
        "Housing Starts",
        "Number of new residential construction projects that have begun.\n"
        "• **Leading Indicator:** Builders don't start homes if they don't think they can sell them."
    ),
}


class EconomyCommand(BaseCommand):
    """Command for economic indicators"""
    name = "economy"
    aliases = ["eco", "macro"]
    description = "Get economic data"
    usage = "!eco CPI"
    
    def __init__(self, provider_manager: ProviderManager, bot_name: str = "Stock Bot"):
        self.providers = provider_manager
        self.bot_name = bot_name

    async def _send_help(self) -> CommandResult:
        lines = [
            "⌘ Economy Command Help",
            "",
            "Usage: !eco <indicator> [chart] [period]",
            "",
            "Examples:",
            "• !eco CPI",
            "• !eco GDP chart (defaults to 5y)",
            "• !eco debt chart 20y",
            "",
            "Supported Indicators:",
            "• CPI, Core CPI, Inflation, PCE",
            "• Unemployment, Jobs, Jobless Claims",
            "• GDP, Real GDP, GDP Growth",
            "• Fed Funds, 10Y/2Y Treasury, Mortgage",
            "• Debt, Deficit",
            "• Retail Sales, Consumer Sentiment, Housing",
            "",
            "Charts:",
            "• Add 'chart' to visualize history.",
            "• Dynamic periods: 1y, 5y, 10y, 25y... up to max.",
            "• Defaults to 5y if not specified.",
        ]
        return CommandResult.ok("\n".join(lines))

    def has_help_flag(self, ctx: CommandContext) -> bool:
        """
        Return False to bypass the default help interception.
        We handle help logic manually in execute() to support specific indicator help.
        """
        return False
    
    def get_help_result(self) -> CommandResult:
        return self._send_help()

    async def execute(self, ctx: CommandContext) -> CommandResult:
        if not ctx.args:
            return CommandResult.error(f"Usage: {self.usage}")
        
        # Check if help flag is present
        want_help = any(arg.lower() in ("-h", "-help", "--help", "help") for arg in ctx.args)
        
        # Parse arguments (try to identify indicator even if help flag is present)
        # Filter out help flags to find the indicator
        clean_args = [a.upper() for a in ctx.args if a.lower() not in ("-h", "-help", "--help", "help")]
        
        if want_help:
            # If we have an indicator argument, try to show specific help
            if clean_args:
                indicator_arg = clean_args[0]
                # resolve mapping to keys in explanations
                # Check directly in explanations or use INDICATOR_MAPPING to normalize
                from ..providers.fred import INDICATOR_MAPPING, FredProvider
                
                # Check if it's a known indicator key (e.g. CPI, GDP)
                if indicator_arg in ECONOMY_EXPLANATIONS:
                    title, desc = ECONOMY_EXPLANATIONS[indicator_arg]
                    return CommandResult.ok(f"⌘ {title}\n\n{desc}")
                
                # Try finding via mapping (handle aliases/fuzzy inputs if mapped)
                # Reverse mapping search or key search
                # Simple check: Is it a key in INDICATOR_MAPPING?
                if indicator_arg in INDICATOR_MAPPING:
                    # It's a key like "CPI", so it should have been in explanations
                    # If missing from explanations, fallback
                    pass
                
                # If we couldn't find specific help, fallback to main help
                return self._send_help()
            else:
                # No indicator provided, show general help
                return self._send_help()
        
        # Standard execution (no help flag)
        args = [a.upper() for a in ctx.args]
        indicator = args[0]
        
        # Check for chart request
        # valid periods: 1y, 2y, 5y, 10y, max
        valid_periods = {"1Y", "2Y", "5Y", "10Y", "MAX"}
        period = "5Y"  # default
        show_chart = False
        
        if len(args) > 1:
            if "CHART" in args:
                show_chart = True
                args.remove("CHART")
            
            # Check for period in remaining args
            for arg in args[1:]:
                # Allow fixed periods, YTD, or any "NY" pattern (e.g. 15Y)
                if arg in valid_periods or arg == "YTD" or re.match(r"^\d+Y$", arg):
                    period = arg
                    show_chart = True
                    break
        
        try:
            if show_chart:
                # Get historical data
                points, name, unit = await self.providers.get_economy_historical(indicator, period)
                
                # Convert to HistoricalBar objects for ChartGenerator
                from ..providers.base import HistoricalBar
                from ..charts import ChartGenerator, ChartOptions
                
                bars = []
                for date, value in points:
                    bars.append(HistoricalBar(
                        timestamp=date,
                        open=value,
                        high=value,
                        low=value,
                        close=value,
                        volume=0
                    ))
                
                # Determine formatting based on unit/indicator
                # Default
                value_format = "${:,.2f}"
                y_label = "Value"
                
                # Percent cases
                if "%" in unit or "RATE" in name.upper() or "PERCENT" in name.upper():
                    value_format = "{:.2f}%"
                    y_label = "Percent"
                
                # Index cases (CPI, Sentiment)
                elif "INDEX" in name.upper() or "CPI" in name.upper() or "(IND" in unit.upper():
                     value_format = "{:,.1f}"
                     y_label = "Index Value"
                
                # Trillions/Billions (Debt is M USD, GDP is B USD)
                # Trillions/Billions (Debt is M USD, GDP is B USD)
                elif "M USD" in unit.upper():
                    # Check if value is large enough for Trillions (1,000,000 M = 1 T)
                    # Use abs() to handle deficits (negative values)
                    
                    # SCALING LOGIC:
                    scaling_factor = 1.0
                    
                    if abs(points[-1][1]) > 900000: # > 900B (since input is M) -> Trillions
                        scaling_factor = 1_000_000
                        value_format = "${:,.2f} T"
                        y_label = "Trillions of Dollars"
                    elif abs(points[-1][1]) > 900: # > 900M (since input is M) -> Billions
                        scaling_factor = 1_000
                        value_format = "${:,.2f} B"
                        y_label = "Billions of Dollars"
                    else:
                         value_format = "${:,.0f} M"
                         y_label = "Millions of Dollars"
                        
                    # Apply scaling to bars
                    for bar in bars:
                        bar.open /= scaling_factor
                        bar.high /= scaling_factor
                        bar.low /= scaling_factor
                        bar.close /= scaling_factor
                        
                elif "BILLION" in unit.upper() or "B USD" in unit.upper():
                    value_format = "${:,.0f} B"
                    y_label = "Billions of Dollars"
                    
                # Thousands (Jobs)
                elif "K " in unit.upper():
                    value_format = "{:,.0f}K"
                    y_label = "Thousands"
                
                # Generate chart
                options = ChartOptions(
                    chart_type="line",
                    show_volume=False,
                    value_format=value_format,
                    y_label=y_label,
                    fill_area=True,
                    line_color="#FF9800", # Bloomberg Terminal Amber
                )
                
                generator = ChartGenerator(bot_name=self.bot_name)

                # Use name provided by FredProvider (which is usually descriptive)
                # Ensure current_price is scaled if we applied scaling
                current_val = points[-1][1]
                if "scaling_factor" in locals():
                    current_val /= scaling_factor

                from ..executor import run_blocking
                chart_b64 = await run_blocking(
                    generator.generate,
                    symbol=name.split(":")[0],
                    bars=bars,
                    period=period,
                    current_price=current_val,
                    change_percent=None,
                    options=options,
                    timeout=30.0,
                )
                
                return CommandResult(
                    text=f"⌂ {name} ({points[-1][0].strftime('%Y-%m-%d')})\nValue: {points[-1][1]}{unit}",
                    success=True,
                    attachments=[chart_b64]
                )
            
            else:
                # Standard data request
                data = await self.providers.get_economy_data(indicator)
                
                lines = [
                    f"⌂ {data.name}",
                    f"Value: {data.value}{data.unit}",
                    f"Date: {data.date.strftime('%Y-%m-%d')}"
                ]
                if data.previous:
                     lines.append(f"Prev: {data.previous}{data.unit}")
                
                return CommandResult.ok("\n".join(lines))
                
        except ProviderError as e:
             return CommandResult.error(f"Economy data unavailable: {e}")


class ProRequiredCommand(BaseCommand):
    """
    Stub command for features requiring Polygon Pro plan.
    Returns a helpful message directing users to upgrade.
    """
    
    def __init__(self, name: str, aliases: list[str], description: str, usage: str):
        self._name = name
        self._aliases = aliases
        self._description = description
        self._usage = usage
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def aliases(self) -> list[str]:
        return self._aliases
    
    @property
    def description(self) -> str:
        return self._description
    
    @property
    def usage(self) -> str:
        return self._usage
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        return CommandResult.error(
            f"The !{self._name} command requires a Polygon.io paid plan.\n\n"
            f"› Upgrade at polygon.io/pricing\n"
            f"› Set MASSIVE_PRO=true in your .env after upgrading"
        )


class ChartCommand(BaseCommand):
    """
    Command for generating stock price charts.
    
    Supports flags:
      -c             Candlestick chart
      -sma20/50/200  Add SMA overlay
      -bb            Add Bollinger Bands
      -rsi           Add RSI panel
      -compare MSFT  Overlay comparison symbol
    """
    name = "chart"
    aliases = ["ch", "graph"]
    description = "Generate stock price chart"
    usage = "!chart AAPL [1m] [-c] [-sma20] [-bb] [-rsi] [-compare MSFT]"
    help_explanation = """Generates a visual price chart with optional technical indicators.

**Periods:** 1d (intraday), 5d, 1m, 3m, 6m, 1y, 5y, max.

**Options:**
• -c: Candlestick chart. Shows open/high/low/close per bar.
• -sma20/50/200: Overlay moving averages to see trends.
• -bb: Bollinger Bands. Shows volatility and potential reversals.
• -rsi: Add RSI indicator below the chart.
• -compare MSFT: Overlay another stock to compare performance.

**Reading Candlesticks:**
• Green candle: Closed higher than open (bullish).
• Red candle: Closed lower than open (bearish).
• Long wicks: Rejection of prices (reversal signs).

**Pro Tip:** Use "!chart AAPL 1y -sma50 -sma200" to see Golden/Death Cross signals."""

    # Extended help for specific flags
    help_flags = """◈ CHART OPTIONS EXPLAINED

━━━ -c (CANDLESTICK) ━━━
Each bar shows:
• Body: Open to Close price.
• Wicks: High and Low of the period.
• Green = Bullish (close > open). Red = Bearish (close < open).
• Patterns to watch: Doji (indecision), Hammer (reversal), Engulfing (momentum).

━━━ -sma (MOVING AVERAGES) ━━━
• SMA20: Short-term trend (1 month).
• SMA50: Medium-term. Institutions watch this.
• SMA200: Long-term. THE most important level.
• GOLDEN CROSS: SMA50 crosses ABOVE SMA200. Major BUY signal.
• DEATH CROSS: SMA50 crosses BELOW SMA200. Major SELL signal.

━━━ -bb (BOLLINGER BANDS) ━━━
• Upper/Lower bands show 2 standard deviations from 20-SMA.
• Price near UPPER band = potentially overbought.
• Price near LOWER band = potentially oversold.
• Band SQUEEZE (narrow) = volatility coming. Breakout expected.

━━━ -rsi (RSI PANEL) ━━━
• RSI > 70: Overbought. May be expensive.
• RSI < 30: Oversold. May be cheap.
• RSI divergence from price = potential reversal.

━━━ -compare (COMPARISON) ━━━
• Overlays another symbol to compare performance.
• Shows relative strength between two stocks.
• Example: !chart AAPL 1y -compare SPY (AAPL vs market)."""
    
    def __init__(self, provider_manager: ProviderManager, bot_name: str = "Stock Bot"):
        self.providers = provider_manager
        self.bot_name = bot_name
        self._generator = None
    
    def _get_generator(self):
        """Lazy-load chart generator to avoid matplotlib import at startup."""
        if self._generator is None:
            from ..charts import ChartGenerator
            self._generator = ChartGenerator(
                theme="dark",
                width=800,
                height=500,
                bot_name=self.bot_name
            )
        return self._generator
    
    def _parse_args(self, args: list[str]) -> tuple[str, str, dict]:
        """
        Parse command arguments into symbol, period, and options.
        
        Returns:
            (symbol, period, options_dict)
        """
        symbol = None
        period = "1m"  # Default
        options = {
            "chart_type": "line",
            "sma_periods": [],
            "bollinger": False,
            "rsi": False,
            "compare": None,  # Comparison symbol
        }
        from ..utils import join_names
        args = join_names(args)
        
        valid_periods = {"1d", "5d", "1w", "1m", "3m", "6m", "1y", "ytd", "5y", "max"}
        
        i = 0
        while i < len(args):
            arg = args[i]
            arg_lower = arg.lower()
            
            # Flags
            if arg_lower == "-c" or arg_lower == "--candle":
                options["chart_type"] = "candle"
            elif arg_lower.startswith("-sma"):
                # Parse SMA period: -sma20, -sma50, -sma200
                try:
                    period_num = int(arg_lower.replace("-sma", ""))
                    if period_num > 0:
                        options["sma_periods"].append(period_num)
                except ValueError:
                    pass
            elif arg_lower == "-bb" or arg_lower == "--bollinger":
                options["bollinger"] = True
            elif arg_lower == "-rsi":
                options["rsi"] = True
            elif arg_lower == "-compare" or arg_lower == "--compare":
                # Next arg is the comparison symbol
                if i + 1 < len(args) and not args[i + 1].startswith("-"):
                    options["compare"] = args[i + 1]  # Don't uppercase - resolver handles it
                    i += 1
            # Period
            elif arg_lower in valid_periods:
                period = arg_lower
            # Symbol (first non-flag, non-period argument)
            elif symbol is None and not arg.startswith("-"):
                symbol = arg  # Don't uppercase - resolver handles it
            
            i += 1
        
        return symbol, period, options
    
    async def execute(self, ctx: CommandContext) -> CommandResult:
        # Check for -help flag first
        if self.has_help_flag(ctx):
            # Check if any specific flags are present to give detailed help
            args_lower = [a.lower() for a in ctx.args]
            has_specific = any(f in args_lower for f in ["-c", "-sma", "-bb", "-rsi", "-compare"])
            if has_specific or any(a.startswith("-sma") for a in args_lower):
                return CommandResult.ok(self.help_flags)
            return self.get_help_result()
        
        if not ctx.args:
            return CommandResult.error(
                f"Usage: {self.usage}\n"
                f"Periods: 1d, 5d, 1m, 3m, 6m, 1y, ytd\n"
                f"Flags: -c (candle), -sma20/50/200, -bb, -rsi"
            )
        
        # Parse arguments
        symbol, period, opts = self._parse_args(ctx.args)
        
        if not symbol:
            return CommandResult.error("Symbol required. Example: !chart AAPL 1m -c")
        
        # Resolve symbol (e.g., "apple" → "AAPL")
        from ..utils import resolve_symbol
        symbol, _ = await resolve_symbol(symbol)
        
        # Also resolve comparison symbol if provided
        if opts["compare"]:
            opts["compare"], _ = await resolve_symbol(opts["compare"])
        
        # Validate symbol
        valid, result = validate_symbol(symbol)
        if not valid:
            return CommandResult.error(result)
        
        # Map period to provider parameters
        from ..charts.generator import EARLIER_BARS_PERIOD, get_period_params
        from ..charts import ChartOptions
        provider_period, interval = get_period_params(period)
        
        # Build ChartOptions
        chart_options = ChartOptions(
            chart_type=opts["chart_type"],
            sma_periods=opts["sma_periods"],
            bollinger=opts["bollinger"],
            rsi=opts["rsi"],
            show_volume=True,
            comparison_symbol=opts["compare"],
        )
        
        try:
            # Get historical data
            bars = await self.providers.get_historical(
                symbol=symbol,
                period=provider_period,
                interval=interval
            )
            
            if not bars:
                return CommandResult.error(f"No chart data available for {symbol}")
            
            if opts["sma_periods"] and provider_period in EARLIER_BARS_PERIOD:
                try:
                    longer = await self.providers.get_historical(
                        symbol=symbol,
                        period=EARLIER_BARS_PERIOD[provider_period],
                        interval=interval
                    )
                    chart_options.earlier_closes = [
                        b.close for b in longer if b.timestamp < bars[0].timestamp
                    ]
                except Exception as e:
                    logger.warning(f"No earlier bars for {symbol} averages: {e}")
            available = len(chart_options.earlier_closes) + len(bars)
            chart_options.sma_periods = [
                p for p in chart_options.sma_periods if p <= available
            ]
            
            # Fetch comparison data if requested
            if opts["compare"]:
                try:
                    comp_bars = await self.providers.get_historical(
                        symbol=opts["compare"],
                        period=provider_period,
                        interval=interval
                    )
                    chart_options.comparison_bars = comp_bars
                except Exception as e:
                    # Continue without comparison if fetch fails
                    chart_options.comparison_symbol = None
            
            # Get current quote for title
            day_change_pct = None
            quote = None
            try:
                quote = await self.providers.get_quote(symbol)
                current_price = quote.price
                name = quote.name or symbol
                day_change_pct = quote.change_percent
            except Exception:
                current_price = bars[-1].close
                name = symbol
            
            # A 1d chart shows the day's change as !price does, from the
            # previous close; other periods run from the first bar.
            period_change_pct = ((current_price - bars[0].open) / bars[0].open) * 100
            if period == "1d" and day_change_pct is not None:
                period_change_pct = day_change_pct
            
            # Period label
            period_labels = {
                "1d": "1d", "5d": "5d", "1w": "1w", "1m": "1m",
                "3m": "3m", "6m": "6m", "1y": "1y", "ytd": "ytd",
                "5y": "5y", "max": "all"
            }
            period_label = period_labels.get(period, period)
            
            # Generate chart (CPU-bound; run off the event loop)
            from ..executor import run_blocking
            generator = self._get_generator()
            chart_base64 = await run_blocking(
                generator.generate,
                symbol=symbol,
                bars=bars,
                period=period,
                current_price=current_price,
                change_percent=period_change_pct,
                options=chart_options,
                timeout=30.0,
            )
            
            # Build caption
            sign = "+" if period_change_pct >= 0 else ""
            indicator = "▲" if period_change_pct >= 0 else "▼"
            
            # Add indicator labels
            indicator_labels = []
            if chart_options.chart_type == "candle":
                indicator_labels.append("candle")
            if chart_options.sma_periods:
                indicator_labels.append(f"SMA{'/'.join(map(str, chart_options.sma_periods))}")
            if chart_options.bollinger:
                indicator_labels.append("BB")
            if chart_options.rsi:
                indicator_labels.append("RSI")
            if chart_options.comparison_symbol and chart_options.comparison_bars:
                indicator_labels.append(f"vs {chart_options.comparison_symbol}")
            
            indicator_str = f" [{', '.join(indicator_labels)}]" if indicator_labels else ""
            
            caption = (
                f"{name} ({symbol}){indicator_str}\n"
                f"{Symbols.PRICE} {format_price(current_price)} "
                f"{indicator} {sign}{period_change_pct:.2f}% {period_label}\n"
                f"{quote_time_line([quote] if quote else [])}"
            )
            extended = extended_line(quote) if quote else None
            if extended:
                caption += f"\n{extended}"
            
            return CommandResult.with_chart(caption, chart_base64)
            
        except SymbolNotFoundError:
            return CommandResult.error(f"Symbol not found: {symbol}")
        except ProviderError as e:
            return CommandResult.error(f"Chart data unavailable: {e}")
        except ImportError as e:
            return CommandResult.error(
                f"Charts require dependencies. Install: pip install matplotlib mplfinance pandas\n"
                f"Error: {e}"
            )
        except Exception as e:
            return CommandResult.error(f"Chart generation failed: {type(e).__name__}")



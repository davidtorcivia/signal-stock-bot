"""
Tests for bot commands.
"""

import asyncio

import pytest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.bots.models import Bot
from src.commands import (
    ChartCommand,
    CommandDispatcher,
    CommandContext,
    PriceCommand,
    QuoteCommand,
    MarketCommand,
    HelpCommand,
)
from src.commands.base import BaseCommand, CommandResult
from src.providers import HistoricalBar, Quote, Fundamentals, SymbolNotFoundError


class TestCommandDispatcher:
    """Tests for command dispatcher"""
    
    def test_parse_simple_command(self, dispatcher):
        """Test parsing a simple command"""
        result = dispatcher.parse_message("!price AAPL")
        
        assert result is not None
        command, args = result
        assert command == "price"
        assert args == ["AAPL"]
    
    def test_parse_command_multiple_args(self, dispatcher):
        """Test parsing command with multiple arguments"""
        result = dispatcher.parse_message("!price AAPL MSFT GOOGL")
        
        assert result is not None
        command, args = result
        assert command == "price"
        assert args == ["AAPL", "MSFT", "GOOGL"]
    
    def test_parse_command_no_args(self, dispatcher):
        """Test parsing command without arguments"""
        result = dispatcher.parse_message("!market")
        
        assert result is not None
        command, args = result
        assert command == "market"
        assert args == []
    
    def test_parse_non_command(self, dispatcher):
        """Test that non-commands return None"""
        result = dispatcher.parse_message("Just a regular message")
        assert result is None
    
    def test_parse_different_prefix(self):
        """Test command with different prefix"""
        d = CommandDispatcher(prefix="/")
        result = d.parse_message("/price AAPL")
        
        assert result is not None
        command, args = result
        assert command == "price"
    
    @pytest.mark.asyncio
    async def test_dispatch_unknown_command(self, dispatcher):
        """Test dispatching unknown command"""
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!unknowncommand",
        )
        
        assert result is not None
        assert not result.success
        assert "unknown" in result.text.lower()
    
    @pytest.mark.asyncio
    async def test_dispatch_non_command(self, dispatcher):
        """Test dispatching non-command returns None"""
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="Hello there",
        )
        
        assert result is None


class TestPriceCommand:
    """Tests for price command"""
    
    @pytest.mark.asyncio
    async def test_single_symbol(self, mock_provider_manager, sample_quote):
        """Test price command with single symbol"""
        mock_provider_manager.get_quote.return_value = sample_quote
        
        cmd = PriceCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!price AAPL",
            command="price",
            args=["AAPL"],
        )
        
        result = await cmd.execute(ctx)
        
        assert result.success
        assert "Apple Inc." in result.text
        assert "$185.92" in result.text
        assert "▲" in result.text  # Positive change (unicode triangle)
    
    @pytest.mark.asyncio
    async def test_multiple_symbols(self, mock_provider_manager, sample_quotes):
        """Test price command with multiple symbols"""
        mock_provider_manager.get_quotes.return_value = sample_quotes
        
        cmd = PriceCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!price AAPL MSFT GOOGL",
            command="price",
            args=["AAPL", "MSFT", "GOOGL"],
        )
        
        result = await cmd.execute(ctx)
        
        assert result.success
        assert "AAPL" in result.text
        assert "MSFT" in result.text
        assert "GOOGL" in result.text
    
    @pytest.mark.asyncio
    async def test_no_args(self, mock_provider_manager):
        """Test price command without arguments"""
        cmd = PriceCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!price",
            command="price",
            args=[],
        )
        
        result = await cmd.execute(ctx)
        
        assert not result.success
        assert "Usage" in result.text
    
    @pytest.mark.asyncio
    async def test_invalid_symbol(self, mock_provider_manager):
        """Test price command with invalid symbol"""
        mock_provider_manager.get_quote.side_effect = SymbolNotFoundError("Not found")
        
        cmd = PriceCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!price INVALID",
            command="price",
            args=["INVALID"],
        )
        
        result = await cmd.execute(ctx)
        
        assert not result.success
        assert "not found" in result.text.lower()
    
    @pytest.mark.asyncio
    async def test_negative_change(self, mock_provider_manager):
        """Test price display with negative change"""
        quote = Quote(
            symbol="TSLA",
            price=248.50,
            change=-5.20,
            change_percent=-2.05,
            volume=98000000,
            timestamp=datetime.now(),
            provider="yahoo",
            name="Tesla, Inc.",
        )
        mock_provider_manager.get_quote.return_value = quote
        
        cmd = PriceCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!price TSLA",
            command="price",
            args=["TSLA"],
        )
        
        result = await cmd.execute(ctx)
        
        assert result.success
        assert "▼" in result.text  # Negative change indicator (unicode triangle)


class TestQuoteCommand:
    """Tests for quote command"""
    
    @pytest.mark.asyncio
    async def test_detailed_quote(self, mock_provider_manager, sample_quote):
        """Test detailed quote display"""
        mock_provider_manager.get_quote.return_value = sample_quote
        
        cmd = QuoteCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!quote AAPL",
            command="quote",
            args=["AAPL"],
        )
        
        result = await cmd.execute(ctx)
        
        assert result.success
        assert "Open:" in result.text
        assert "High:" in result.text
        assert "Low:" in result.text
        assert "Volume:" in result.text


class TestMarketCommand:
    """Tests for market command"""
    
    @pytest.mark.asyncio
    async def test_market_overview(self, mock_provider_manager):
        """Test market overview display"""
        now = datetime.now()
        mock_provider_manager.get_quotes.return_value = {
            "^GSPC": Quote(
                symbol="^GSPC", price=5123.41, change=38.25, change_percent=0.75,
                volume=0, timestamp=now, provider="yahoo", name="S&P 500"
            ),
            "^DJI": Quote(
                symbol="^DJI", price=38654.42, change=196.00, change_percent=0.51,
                volume=0, timestamp=now, provider="yahoo", name="Dow Jones"
            ),
        }
        
        cmd = MarketCommand(mock_provider_manager)
        ctx = CommandContext(
            sender="+15551234567",
            group_id=None,
            raw_message="!market",
            command="market",
            args=[],
        )
        
        result = await cmd.execute(ctx)
        
        assert result.success
        assert "Market Overview" in result.text
        assert "S&P 500" in result.text


class TestHelpCommand:
    """Tests for help command"""
    
    @pytest.mark.asyncio
    async def test_general_help(self, dispatcher):
        """Test general help output"""
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!help",
        )
        
        assert result is not None
        assert result.success
        assert "price" in result.text.lower()
        assert "quote" in result.text.lower()
        assert "market" in result.text.lower()
    
    @pytest.mark.asyncio
    async def test_specific_command_help(self, dispatcher):
        """Test help for specific command"""
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!help price",
        )
        
        assert result is not None
        assert result.success
        assert "price" in result.text.lower()
        assert "Usage" in result.text
    
    @pytest.mark.asyncio
    async def test_specific_help_includes_the_long_explanation(self, dispatcher):
        """!help quote says what !quote -help says"""
        result = await dispatcher.dispatch(
            sender="+15551234567", message="!help quote",
        )
        assert QuoteCommand.help_explanation in result.text

        # StatusCommand has none; don't print the placeholder
        result = await dispatcher.dispatch(
            sender="+15551234567", message="!help status",
        )
        assert "No simplified explanation" not in result.text

    @pytest.mark.asyncio
    async def test_help_unknown_command(self, dispatcher):
        """Test help for unknown command"""
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!help unknowncmd",
        )
        
        assert result is not None
        assert not result.success


class TestCommandAliases:
    """Tests for command aliases"""
    
    @pytest.mark.asyncio
    async def test_price_alias_p(self, dispatcher, mock_provider_manager, sample_quote):
        """Test !p alias for price"""
        mock_provider_manager.get_quote.return_value = sample_quote
        
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!p AAPL",
        )
        
        assert result is not None
        assert result.success
    
    @pytest.mark.asyncio
    async def test_quote_alias_q(self, dispatcher, mock_provider_manager, sample_quote):
        """Test !q alias for quote"""
        mock_provider_manager.get_quote.return_value = sample_quote
        
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!q AAPL",
        )
        
        assert result is not None
        assert result.success
    
    @pytest.mark.asyncio
    async def test_market_alias_m(self, dispatcher, mock_provider_manager):
        """Test !m alias for market"""
        mock_provider_manager.get_quotes.return_value = {}
        
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!m",
        )
        
        assert result is not None
        # Even with empty quotes, command should execute
    
    @pytest.mark.asyncio
    async def test_help_alias_question(self, dispatcher):
        """Test !? alias for help"""
        result = await dispatcher.dispatch(
            sender="+15551234567",
            message="!?",
        )
        
        assert result is not None
        assert result.success


class TestChartCaption:
    """The change in a chart caption has to match the price beside it"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("period, expected", [
        ("1d", "$110.00 ▼ -2.80% 1d"),   # the day's change, as in !price
        ("1m", "$110.00 ▲ +10.00% 1m"),  # first bar's open to the live price
    ])
    async def test_change_agrees_with_price(
        self, mock_provider_manager, period, expected,
    ):
        now = datetime.now()
        mock_provider_manager.get_historical.return_value = [
            HistoricalBar(now, 100.0, 101.0, 99.0, 100.0, 1),
            HistoricalBar(now, 100.0, 101.0, 99.0, 100.2, 1),
        ]
        mock_provider_manager.get_quote.return_value = Quote(
            symbol="NVDA", price=110.0, change=-3.17, change_percent=-2.80,
            volume=1, timestamp=now, provider="yahoo", name="NVIDIA",
        )
        command = ChartCommand(mock_provider_manager)
        command._generator = MagicMock(generate=MagicMock(return_value="png"))
        with patch(
            "src.utils.resolve_symbol", AsyncMock(return_value=("NVDA", None)),
        ):
            result = await command.execute(CommandContext(
                sender="+15551234567", group_id=None,
                raw_message=f"!chart NVDA {period}", command="chart",
                args=["NVDA", period],
            ))
        assert result.success
        assert expected in result.text


class _Recorder(BaseCommand):
    """A command that records its context and answers with its own name."""
    description = usage = ""

    def __init__(self, name, seen, result=None):
        self.name = name
        self.seen = seen
        self.result = result

    async def execute(self, ctx):
        self.seen.append((self.name, ctx.raw_message, ctx.args))
        return self.result or CommandResult.ok(self.name)


class TestCommandChaining:
    @pytest.fixture
    def seen(self):
        return []

    @pytest.fixture
    def chain(self, seen):
        d = CommandDispatcher()
        for name in ("ask", "price", "news", "tldr", "tip"):
            d.register(_Recorder(name, seen))
        d.commands["sigil"] = d.commands["ask"]  # live ask_command_name alias
        return d

    @pytest.mark.parametrize("message", [
        "!ask hey there! how are you holding up today?",
        "!ask should I sell! news says buy",
        "!ask what does !price do",
        "!sigil wow! news !news AAPL",
        "!tip 5 nice trade! price it in",
    ])
    async def test_exclamation_mark_in_text_is_not_a_new_command(
        self, chain, seen, message,
    ):
        result = await chain.dispatch(sender="u", message=message)
        assert len(seen) == 1
        assert seen[0][1] == message
        assert seen[0][2] == message.split()[1:]
        assert "Unknown command" not in result.text

    @pytest.mark.parametrize("sep", [" ", "\n"])
    async def test_chained_commands_each_run(self, chain, seen, sep):
        await chain.dispatch(
            sender="u", message=sep.join(["!price AAPL", "!tldr AAPL", "!news AAPL"]),
        )
        assert [(n, a) for n, _, a in seen] == [
            ("price", ["AAPL"]), ("tldr", ["AAPL"]), ("news", ["AAPL"]),
        ]

    async def test_ask_at_the_end_of_a_chain_gets_only_its_own_text(self, chain, seen):
        await chain.dispatch(sender="u", message="!price AAPL !ask what does !news do")
        assert seen == [
            ("price", "!price AAPL", ["AAPL"]),
            ("ask", "!ask what does !news do", ["what", "does", "!news", "do"]),
        ]

    async def test_typo_in_a_chain_still_gets_a_suggestion(self, chain):
        result = await chain.dispatch(sender="u", message="!price AAPL !newz AAPL")
        assert "Did you mean: !news" in result.text


class TestInlineSymbols:
    """$SYMBOL in ordinary text: quote card, LLM answer, or silence."""

    LLM_CHAT = SimpleNamespace(
        id=None, key="k", llm_intent=True, allows_command=lambda name: True,
    )

    @pytest.fixture
    def seen(self):
        return []

    @pytest.fixture
    def d(self, seen):
        d = CommandDispatcher(bot_name="Sigil")
        d.register(_Recorder("price", seen))
        d.ask_command = _Recorder("ask", seen)
        return d

    @pytest.mark.parametrize("message, group_id, answered_by", [
        ("Sigil what do you make of $NVDA guidance?", "g", "ask"),
        ("Artaud why is $NVDA down", "g", "ask"),
        ("thoughts on $NVDA?", None, "ask"),
        ("$NVDA", None, "price"),
        ("Sigil $NVDA?", "g", "price"),
        ("Artaud: $NVDA $AMD", "g", "price"),
        ("[@mention: ...0002] $NVDA", "g", "price"),
    ])
    async def test_question_about_a_symbol_goes_to_the_llm(
        self, d, seen, message, group_id, answered_by,
    ):
        artaud = Bot(id=2, slug="artaud", display_name="Artaud", aliases=["artaud"])
        await d.dispatch(
            sender="u", message=message, group_id=group_id, mentioned=bool(group_id),
            addressed_bot=artaud, policy=self.LLM_CHAT,
        )
        assert [name for name, _, _ in seen] == [answered_by]

    async def test_unaddressed_group_symbol_keeps_the_quick_quote(self, d, seen):
        await d.dispatch(
            sender="u", message="nvda chat: $NVDA $AMD", group_id="g",
            policy=self.LLM_CHAT,
        )
        assert [(n, a) for n, _, a in seen] == [("price", ["NVDA", "AMD"])]

    @pytest.mark.parametrize("text, symbols", [
        ("$AAPL, $BTC-USD and $brk.b!", ["AAPL", "BTC-USD", "BRK.B"]),
        ("up big ($nvda).", ["NVDA"]),
        ("A$AP Rocky, Ke$ha, $bitcoin, US$5, $$$cash", []),
    ])
    def test_only_whole_words_are_symbols(self, d, text, symbols):
        assert d.extract_inline_symbols(text) == symbols

    @pytest.mark.parametrize("found", [True, False])
    async def test_failed_lookup_in_group_chatter_is_silent(self, d, seen, found):
        """...and the reactor only stands down when a quote was posted."""
        card = CommandResult.ok("card") if found else CommandResult.error("not found")
        d.register(_Recorder("price", seen, card))
        d.reactor = SimpleNamespace(maybe_react=AsyncMock())
        result = await d.dispatch(
            sender="u", message="oh $hit", group_id="g", target_timestamp=1,
        )
        await asyncio.sleep(0)
        assert result is (card if found else None)
        d.reactor.maybe_react.assert_awaited_once()
        assert d.reactor.maybe_react.await_args.kwargs["bot_will_reply"] is found

    @pytest.mark.parametrize("group_id, mentioned", [("g", True), (None, False)])
    async def test_failed_lookup_is_reported_to_whoever_asked(
        self, d, seen, group_id, mentioned,
    ):
        d.register(_Recorder("price", seen, CommandResult.error("not found")))
        result = await d.dispatch(
            sender="u", message="$HIT", group_id=group_id, mentioned=mentioned,
        )
        assert result.text.endswith("not found")


class TestOversizedMessage:
    PASTE = "Shares of $NVDA rose. " * 10

    @pytest.fixture
    def d(self):
        d = CommandDispatcher(
            max_message_length=50, group_log=AsyncMock(),
            settings_store=MagicMock(),
        )
        d.settings_store.get_int.side_effect = lambda key, default, **kw: (
            10 if key == "group_context_messages" else default
        )
        d.settings_store.get_stripped.return_value = ""
        d.register(_Recorder("price", []))
        return d

    async def test_paste_into_the_group_is_logged_but_not_answered(self, d):
        assert await d.dispatch(sender="u", message=self.PASTE, group_id="g") is None
        assert d.group_log.append.await_args.args == ("g", "u", self.PASTE[:50])

    @pytest.mark.parametrize("group_id, mentioned, message", [
        (None, False, PASTE), ("g", True, PASTE), ("g", False, "!price " + PASTE),
    ])
    async def test_someone_talking_to_the_bot_is_told(
        self, d, group_id, mentioned, message,
    ):
        result = await d.dispatch(
            sender="u", message=message, group_id=group_id, mentioned=mentioned,
        )
        assert "Message too long" in result.text

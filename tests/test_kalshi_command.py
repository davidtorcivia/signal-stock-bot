"""Tests for the !kalshi prediction-market command."""

import pytest

from src.commands.base import CommandContext
from src.commands.kalshi_command import (
    KalshiCommand,
    _format_event,
    _format_event_full,
    _match_events,
    _match_series,
    _price_cents,
    _volume_24h,
)


def _no_series(monkeypatch, cmd):
    """Stub the series catalog empty so unit tests never touch the API."""
    async def empty():
        return []
    monkeypatch.setattr(cmd, "_series_catalog", empty)


def _ctx(args):
    return CommandContext(
        sender="+15551234567",
        group_id=None,
        raw_message="!kalshi " + " ".join(args),
        command="kalshi",
        args=args,
    )


def _event(title, markets, ticker="EVT-26"):
    return {"event_ticker": ticker, "title": title, "markets": markets}


def _market(**kw):
    m = {"ticker": "EVT-26-T1", "yes_sub_title": "Yes outcome"}
    m.update(kw)
    return m


class TestPriceParsing:
    def test_dollars_fixed_point_preferred(self):
        assert _price_cents(_market(last_price_dollars="0.63", last_price=99)) == 63

    def test_legacy_cents_fallback(self):
        assert _price_cents(_market(last_price=41)) == 41

    def test_untraded_uses_book_midpoint(self):
        m = _market(last_price=0, yes_bid_dollars="0.30", yes_ask_dollars="0.36")
        assert _price_cents(m) == 33

    def test_no_data(self):
        assert _price_cents(_market()) is None

    def test_volume_fp_string(self):
        assert _volume_24h(_market(volume_24h_fp="1500")) == 1500


class TestMatching:
    EVENTS = [
        _event("Government Shutdown in 2026?", [_market(volume_24h=10)]),
        _event("Fed rate cut by July?", [_market(volume_24h=5000)]),
        _event("Fed rate cut by December?", [_market(volume_24h=200)]),
        _event("Heat wave in Chicago", [_market(volume_24h=99999)]),
    ]

    def test_all_token_matches_rank_first(self):
        got = _match_events(self.EVENTS, "fed rate cut", 5)
        assert [e["title"] for e in got] == [
            "Fed rate cut by July?", "Fed rate cut by December?",
        ]

    def test_volume_breaks_ties(self):
        got = _match_events(self.EVENTS, "fed", 5)
        assert got[0]["title"] == "Fed rate cut by July?"

    def test_substring_tokens(self):
        got = _match_events(self.EVENTS, "shutdown", 5)
        assert len(got) == 1 and "Shutdown" in got[0]["title"]

    def test_no_match(self):
        assert _match_events(self.EVENTS, "zebra futures", 5) == []

    def test_limit(self):
        assert len(_match_events(self.EVENTS, "fed", 1)) == 1


class TestSeriesMatching:
    CATALOG = [
        {"ticker": "KXBTCD", "title": "Bitcoin price today", "category": "Crypto", "tags": ["BTC"]},
        {"ticker": "KXBTCMAXW", "title": "How high will Bitcoin get this week?", "category": "Crypto", "tags": ["BTC"]},
        {"ticker": "KXHIGHNY", "title": "Highest temperature in NYC", "category": "Climate", "tags": []},
    ]

    def test_all_tokens_required(self):
        assert _match_series(self.CATALOG, "bitcoin temperature", 5) == []

    def test_tag_matches(self):
        got = _match_series(self.CATALOG, "btc", 5)
        assert len(got) == 2

    def test_shorter_title_ranks_first(self):
        got = _match_series(self.CATALOG, "bitcoin", 5)
        assert got[0]["ticker"] == "KXBTCD"


class TestFormatting:
    def test_search_truncation_names_drilldown_ticker(self):
        ev = _event(
            "BTC price today?",
            [_market(last_price=i + 2, volume_24h=i) for i in range(6)],
            ticker="KXBTCD-26JUN12",
        )
        lines = _format_event(ev, max_markets=3)
        assert lines[-1] == "  … +3 more — !kalshi KXBTCD-26JUN12 for all outcomes"

    def test_full_board_shows_all_live_outcomes(self):
        ev = _event(
            "BTC price today?",
            [
                _market(yes_sub_title="$60k or above", last_price=99),
                _market(yes_sub_title="$63k or above", last_price=63),
                _market(yes_sub_title="$64k or above", last_price=29),
                _market(yes_sub_title="$70k or above", last_price=1),
                _market(yes_sub_title="$80k or above", last_price=0),
            ],
        )
        text = "\n".join(_format_event_full(ev))
        # the live belly of the ladder is fully shown, in API order
        assert "$63k or above: 63%" in text
        assert "$64k or above: 29%" in text
        assert text.index("$63k") < text.index("$64k")
        # pinned tails are folded into summary lines, not listed
        assert "$60k" not in text and "$70k" not in text
        assert "1 outcome(s) at ≥99%" in text
        assert "2 outcome(s) at ≤1%" in text

    def test_full_board_single_market(self):
        ev = _event("One-off?", [_market(last_price=40)], ticker="KXONE-26")
        lines = _format_event_full(ev)
        assert len(lines) == 2 and ": 40%" in lines[1]


class TestSearchMerge:
    @pytest.mark.asyncio
    async def test_series_events_lead_and_dedupe(self, monkeypatch):
        cmd = KalshiCommand()

        async def fake_catalog():
            return [{"ticker": "KXBTCD", "title": "Bitcoin price today",
                     "category": "Crypto", "tags": ["BTC"]}]

        async def fake_index():
            # Same event also present in the index — must not duplicate.
            return [
                _event("Bitcoin price today at 5pm?", [_market(last_price=50)], ticker="KXBTCD-25JUN13"),
                _event("Will a bitcoin ETF launch?", [_market(last_price=20)], ticker="KXBTCETF-26"),
            ]

        async def fake_series_events(_ticker):
            return [_event("Bitcoin price today at 5pm?",
                           [_market(last_price_dollars="0.55")], ticker="KXBTCD-25JUN13")]

        monkeypatch.setattr(cmd, "_series_catalog", fake_catalog)
        monkeypatch.setattr(cmd, "_event_index", fake_index)
        monkeypatch.setattr(cmd, "_events_for_series", fake_series_events)

        got, exact = await cmd._search("bitcoin", 5)
        tickers = [e["event_ticker"] for e in got]
        assert tickers == ["KXBTCD-25JUN13", "KXBTCETF-26"]
        assert exact
        # The live series fetch (55¢), not the stale index copy, won.
        assert _price_cents(got[0]["markets"][0]) == 55

    @pytest.mark.asyncio
    async def test_partial_only_is_marked_inexact(self, monkeypatch):
        cmd = KalshiCommand()
        _no_series(monkeypatch, cmd)

        async def fake_index():
            return [_event("Government spending cuts", [_market(last_price=10)])]
        monkeypatch.setattr(cmd, "_event_index", fake_index)

        got, exact = await cmd._search("government shutdown", 5)
        assert got and not exact

        result = await cmd.execute(_ctx(["government", "shutdown"]))
        assert "no exact match" in result.text

    @pytest.mark.asyncio
    async def test_a_year_picks_the_event_and_keeps_the_series(self, monkeypatch):
        """The series is just "Presidential election"; the year is only in
        its events."""
        cmd = KalshiCommand()

        async def fake_catalog():
            return [{"ticker": "KXPRES", "title": "Presidential election"}]

        async def fake_index():
            return []

        async def fake_series_events(_ticker):
            return [
                _event("Presidential election in France 2027", [_market(last_price=50)], ticker="KXPRES-27"),
                _event("Presidential election 2028", [_market(last_price=20)], ticker="KXPRES-28"),
            ]

        monkeypatch.setattr(cmd, "_series_catalog", fake_catalog)
        monkeypatch.setattr(cmd, "_event_index", fake_index)
        monkeypatch.setattr(cmd, "_events_for_series", fake_series_events)

        got, exact = await cmd._search("election 2028", 5)
        assert [e["event_ticker"] for e in got] == ["KXPRES-28", "KXPRES-27"]
        assert exact
        got, exact = await cmd._search("election 2032", 5)
        assert len(got) == 2 and not exact

    @pytest.mark.asyncio
    async def test_a_strike_matches_however_the_commas_fall(self, monkeypatch):
        cmd = KalshiCommand()
        _no_series(monkeypatch, cmd)

        async def fake_index():
            return [_event("Bitcoin in 2026", [_market(yes_sub_title="$150,000 or above")])]
        monkeypatch.setattr(cmd, "_event_index", fake_index)
        for typed in ("bitcoin 150000", "bitcoin 150,000", "bitcoin $150,000"):
            _, exact = await cmd._search(typed, 5)
            assert exact, typed


class TestExecute:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("typed, searched", [
        ("election 2028", ("election 2028", 5)),
        ("world cup winner 2026", ("world cup winner 2026", 5)),
        ("bitcoin above 100000 in 2026", ("bitcoin above 100000 in 2026", 5)),
        ("shutdown 8", ("shutdown", 8)),
        ("top 10 songs", ("top 10 songs", 5)),
        ("shutdown -n 8", ("shutdown", 8)),
    ])
    async def test_only_a_small_last_number_is_a_count(self, typed, searched, monkeypatch):
        cmd = KalshiCommand()
        calls = []

        async def fake_search(query, count):
            calls.append((query, count))
            return [], True
        monkeypatch.setattr(cmd, "_search", fake_search)
        await cmd.execute(_ctx(typed.split()))
        assert calls == [searched]

    @pytest.mark.asyncio
    async def test_no_args_is_error(self):
        cmd = KalshiCommand()
        result = await cmd.execute(_ctx([]))
        assert not result.success

    @pytest.mark.asyncio
    async def test_search_formats_matches(self, monkeypatch):
        cmd = KalshiCommand()
        _no_series(monkeypatch, cmd)

        async def fake_index():
            return [_event(
                "Fed rate cut by July?",
                [_market(last_price_dollars="0.27", volume_24h=1234)],
            )]
        monkeypatch.setattr(cmd, "_event_index", fake_index)

        result = await cmd.execute(_ctx(["fed", "rate", "cut"]))
        assert result.success
        assert "Fed rate cut by July?" in result.text
        assert ": 27%" in result.text

    @pytest.mark.asyncio
    async def test_ticker_path_then_search_fallback(self, monkeypatch):
        """An unknown all-caps ticker should fall back to text search."""
        cmd = KalshiCommand()
        _no_series(monkeypatch, cmd)

        async def fake_lookup(_ticker):
            return None

        async def fake_index():
            return [_event("CPI2026 special", [_market(last_price=50)])]
        monkeypatch.setattr(cmd, "_lookup_ticker", fake_lookup)
        monkeypatch.setattr(cmd, "_event_index", fake_index)

        result = await cmd.execute(_ctx(["CPI2026"]))
        assert result.success
        assert "CPI2026 special" in result.text

    @pytest.mark.asyncio
    async def test_count_flag_clamped(self, monkeypatch):
        cmd = KalshiCommand()
        _no_series(monkeypatch, cmd)
        events = [
            _event(f"Fed market {i}", [_market(volume_24h=i)], ticker=f"E{i}")
            for i in range(12)
        ]

        async def fake_index():
            return events
        monkeypatch.setattr(cmd, "_event_index", fake_index)

        result = await cmd.execute(_ctx(["fed", "-n", "99"]))
        assert result.text.count("◆") == 10  # clamped to max 10

    @pytest.mark.asyncio
    async def test_api_failure_is_clean_error(self, monkeypatch):
        cmd = KalshiCommand()
        _no_series(monkeypatch, cmd)

        async def boom():
            raise RuntimeError("connection reset")
        monkeypatch.setattr(cmd, "_event_index", boom)

        result = await cmd.execute(_ctx(["fed"]))
        assert not result.success
        assert "Kalshi lookup failed" in result.text

    @pytest.mark.asyncio
    async def test_help_flag(self):
        cmd = KalshiCommand()
        result = await cmd.execute(_ctx(["-help"]))
        assert result.success
        assert "implied probability" in result.text.lower() or "63" in result.text

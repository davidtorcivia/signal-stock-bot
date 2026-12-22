"""!alert: what it accepts and what it saves."""

import pytest

from src.commands.alert_commands import AlertCommand
from src.commands.base import CommandContext
from src.database import AlertsDB, hash_phone
from src.providers import ProviderError, SymbolNotFoundError

SENDER = "+15550001111"


async def _alert(pm, tmp_path, text):
    """Run `!alert <text>` and return (result, saved alerts)."""
    db = AlertsDB(str(tmp_path / "alerts.db"))
    result = await AlertCommand(pm, db).execute(CommandContext(
        sender=SENDER, group_id="g1", raw_message=f"!alert {text}",
        command="alert", args=text.split(),
    ))
    return result, await db.get_active_alerts(hash_phone(SENDER))


@pytest.mark.asyncio
async def test_a_symbol_that_does_not_exist_is_refused(mock_provider_manager, tmp_path):
    mock_provider_manager.get_quote.side_effect = SymbolNotFoundError("nope")
    result, saved = await _alert(mock_provider_manager, tmp_path, "APPL above 200")
    assert not result.success
    assert "APPL" in result.text
    assert saved == []


@pytest.mark.asyncio
async def test_an_outage_does_not_stop_an_alert_being_set(mock_provider_manager, tmp_path):
    mock_provider_manager.get_quote.side_effect = ProviderError("rate limited")
    result, saved = await _alert(mock_provider_manager, tmp_path, "AAPL above 200")
    assert result.success
    assert [a["symbol"] for a in saved] == ["AAPL"]


@pytest.mark.asyncio
@pytest.mark.parametrize("typed, condition, target", [
    ("AAPL above 200", "above", 200),
    ("AAPL > 200", "above", 200),
    ("AAPL >200", "above", 200),
    ("AAPL>=$200", "above", 200),
    ("AAPL over $1,250.50", "above", 1250.5),
    ("AAPL < 200", "below", 200),
    ("AAPL Under 200", "below", 200),
    ("AAPL change 5%", "change_pct", 5),
])
async def test_the_usual_ways_to_type_a_condition(
    typed, condition, target, mock_provider_manager, sample_quote, tmp_path,
):
    mock_provider_manager.get_quote.return_value = sample_quote
    result, saved = await _alert(mock_provider_manager, tmp_path, typed)
    assert result.success, result.text
    assert [(a["condition"], a["target_value"]) for a in saved] == [(condition, target)]


@pytest.mark.asyncio
async def test_an_unknown_condition_is_refused(mock_provider_manager, tmp_path):
    result, saved = await _alert(mock_provider_manager, tmp_path, "AAPL near 200")
    assert not result.success
    assert saved == []


@pytest.mark.parametrize("error, raised", [
    ("limit", ProviderError), ("network", ProviderError), ("missing", SymbolNotFoundError),
])
def test_yahoo_tells_an_outage_from_a_bad_ticker(monkeypatch, error, raised):
    from yfinance.exceptions import YFRateLimitError

    from src.providers import yahoo

    failure = {"limit": YFRateLimitError(), "network": OSError("down"), "missing": KeyError("x")}[error]

    class _Ticker:
        def __init__(self, *_a, **_k):
            pass

        @property
        def info(self):
            raise failure

        fast_info = info

    monkeypatch.setattr(yahoo.yf, "Ticker", _Ticker)
    with pytest.raises(ProviderError) as caught:
        yahoo.YahooFinanceProvider()._get_quote_sync("AAPL")
    assert type(caught.value) is raised

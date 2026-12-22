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

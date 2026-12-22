"""Tests for the background resolver's retry and give-up behaviour."""

import time
from types import SimpleNamespace

import pytest

from src.predictions import PredictionStore
from src.predictions_resolver import PredictionResolver

HOUR = 3600


class _LLM:
    """Always ready; every reply is `content` (an exception is raised)."""

    def __init__(self, content="I really can't say."):
        self.content = content
        self.calls = 0

    def status(self):
        return {"ready": True}

    async def chat_messages(self, *args, **kwargs):
        self.calls += 1
        if isinstance(self.content, Exception):
            raise self.content
        return {"role": "assistant", "content": self.content}


class _NoQuotes:
    async def get_quote(self, ticker):
        raise RuntimeError(f"no such ticker {ticker}")


class _Signal:
    def __init__(self):
        self.sent = []

    async def send_message(self, *, message, **kwargs):
        self.sent.append(message)


@pytest.fixture
async def run(tmp_path, monkeypatch):
    """run(overdue_hours, llm=..., ticker=..., hours=...) sweeps every 15
    minutes for `hours` and returns (prediction, messages sent)."""

    async def _run(overdue_hours, *, llm=None, ticker=None, hours=1):
        store = PredictionStore(db_path=str(tmp_path / "p.db"))
        start = time.time()
        pred_id = await store.create(
            user_hash="h1", user_label="Dave", group_id="g1",
            context_key="group:g1", claim="it happens",
            deadline_utc=start - overdue_hours * HOUR,
            ticker=ticker, threshold=20.0 if ticker else None,
            direction="above" if ticker else None,
        )
        signal = _Signal()
        resolver = PredictionResolver(
            store=store, provider_manager=_NoQuotes(), signal_handler=signal,
            llm_client=llm,
        )
        for sweep in range(int(hours * 4)):
            now = start + sweep * 900
            monkeypatch.setattr(
                "src.predictions_resolver.time",
                SimpleNamespace(time=lambda: now), raising=False,
            )
            await resolver.sweep_once()
        return await store.get(pred_id), signal.sent

    return _run


@pytest.mark.asyncio
async def test_unjudgeable_claim_is_asked_hourly_then_closed(run):
    llm = _LLM()
    pred, sent = await run(72, llm=llm, hours=24)
    assert llm.calls == 8
    assert pred.status == "expired"
    assert len(sent) == 1
    assert "couldn't be judged" in sent[0] and "Dave" in sent[0]


@pytest.mark.asyncio
async def test_unquotable_ticker_is_closed(run):
    pred, sent = await run(72, ticker="VIX", hours=3)
    assert pred.status == "expired"
    assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("overdue, kwargs", [
    (72, dict(ticker="VIX", hours=1)),                       # few tries yet
    (1, dict(ticker="VIX", hours=24)),                       # not old enough
    (72, dict(llm=_LLM(RuntimeError("502")), hours=24)),     # LLM outage
    (72, dict(llm=None, hours=24)),                          # no LLM set up
])
async def test_prediction_stays_open_when_it_may_still_resolve(
    run, overdue, kwargs,
):
    pred, sent = await run(overdue, **kwargs)
    assert pred.status == "pending"
    assert sent == []


@pytest.mark.asyncio
async def test_judged_claim_is_posted(run):
    llm = _LLM('{"verdict": "right", "note": "It did."}')
    pred, sent = await run(1, llm=llm)
    assert (pred.status, pred.verdict) == ("resolved", "right")
    assert llm.calls == 1
    assert "RIGHT" in sent[0]

"""Early-connected pollers hold messages until the bot is wired."""

import asyncio
import json

from src.signal.poller import SignalPoller


async def test_messages_wait_for_ready():
    ready, seen = asyncio.Event(), []

    async def on_message(data):
        seen.append(data["envelope"]["dataMessage"]["message"])
    p = SignalPoller("http://x", "+1", on_message, ready=ready)
    task = asyncio.create_task(p._handle_message({"envelope": {"dataMessage": {"message": "hi"}}}))
    await asyncio.sleep(0.01)
    assert seen == []
    ready.set()
    await task
    assert seen == ["hi"]


async def test_slow_answer_does_not_hold_up_the_next_message(monkeypatch):
    release, done = asyncio.Event(), []

    async def on_message(data):
        text = data["envelope"]["dataMessage"]["message"]
        if text == "deep question":
            await release.wait()
        done.append(text)

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def __aiter__(self):
            for text in ("deep question", "quick one"):
                yield json.dumps({"envelope": {"dataMessage": {"message": text}}})

    monkeypatch.setattr("src.signal.poller.websockets.connect", lambda *a, **kw: Socket())
    p = SignalPoller("http://x", "+1", on_message)
    p._running = True
    await asyncio.wait_for(p._connect_and_listen("ws://x"), timeout=1)
    await asyncio.sleep(0.01)
    assert done == ["quick one"]
    release.set()
    await asyncio.sleep(0.01)
    assert done == ["quick one", "deep question"]

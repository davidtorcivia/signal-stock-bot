"""Signal webhook in, signal-cli REST send out.

Runs the real SignalHandlerPool, CommandDispatcher and BotRegistry (sqlite).
Only signal-cli-rest-api is faked, by a local HTTP server that records every
/v2/send, so the assertions are on which number actually sent what.
"""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from src.bots.models import Bot
from src.bots.registry import BotRegistry
from src.commands.base import BaseCommand, CommandResult
from src.commands.dispatcher import CommandDispatcher
from src.server import create_app
from src.signal.handler import SignalConfig, SignalHandler
from src.signal.pool import SignalHandlerPool

SIGIL, ARTAUD = "+15550000001", "+15550000002"
USER = "+15559990000"
USER_UUID = "user-uuid"
GROUP = "Z3JvdXA="


class WhoCommand(BaseCommand):
    name = "who"
    description = "Say which bot answered."
    usage = "!who"

    async def execute(self, ctx):
        return CommandResult.ok(f"this is {ctx.bot.slug}")


@pytest.fixture
async def signal_api():
    sent = []
    api = SimpleNamespace(sent=sent, delay=0, fail_groups=False)

    async def send(request):
        body = await request.json()
        if api.fail_groups and body["recipients"] != [USER_UUID]:
            return web.json_response({"error": "nope"}, status=500)
        sent.append(body)
        await asyncio.sleep(api.delay)
        return web.json_response({"timestamp": "1"}, status=201)

    async def anything_else(request):
        return web.json_response([])

    app = web.Application()
    app.router.add_post("/v2/send", send)
    app.router.add_route("*", "/{tail:.*}", anything_else)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    api.url = f"http://127.0.0.1:{port}"
    yield api
    await runner.cleanup()


@pytest.fixture
async def bot(tmp_path, signal_api):
    registry = BotRegistry(str(tmp_path / "bots.db"))
    registry.warm_sync()
    sigil = registry.get_by_slug_sync("sigil")
    await registry.upsert(replace(
        sigil, signal_phone=SIGIL, default_for_dm=True, default_for_group=True,
    ))
    await registry.upsert(Bot(
        id=None, slug="artaud", display_name="Artaud", aliases=["artaud"],
        signal_phone=ARTAUD,
    ))
    dispatcher = CommandDispatcher(bot_registry=registry)
    dispatcher.register(WhoCommand())
    pool = SignalHandlerPool(
        default_api_url=signal_api.url, default_phone=SIGIL,
        dispatcher=dispatcher, bot_registry=registry,
    )
    dispatcher.signal_pool = pool
    pool.build()

    async def receive(phone, text, group=None, ts=[1_000]):
        """Deliver one inbound message to the handler polling `phone`."""
        ts[0] += 1
        data = {"message": text, "timestamp": ts[0]}
        if group:
            data["groupInfo"] = {"groupId": group}
        await pool.for_phone(phone).handle_webhook({"envelope": {
            "source": USER, "sourceNumber": USER, "sourceUuid": USER_UUID,
            "timestamp": ts[0], "dataMessage": data,
        }})

    async def disable(slug):
        await registry.upsert(replace(registry.get_by_slug_sync(slug), enabled=False))

    def sends():
        return [(s["number"], s["message"]) for s in signal_api.sent]

    yield SimpleNamespace(
        receive=receive, disable=disable, sends=sends, pool=pool,
        dispatcher=dispatcher,
    )
    for phone in (SIGIL, ARTAUD):
        await pool.for_phone(phone).close()


async def test_dm_to_artaud_is_answered_by_artaud_from_his_number(bot):
    await bot.receive(ARTAUD, "!who")
    assert bot.sends() == [(ARTAUD, "this is artaud")]


async def test_dm_small_talk_gets_no_canned_help_reply(bot):
    await bot.receive(ARTAUD, "lol thanks")
    assert bot.sends() == []


async def test_disabled_bot_number_goes_silent_without_restart(bot):
    await bot.disable("artaud")
    await bot.receive(ARTAUD, "!who")
    await bot.receive(ARTAUD, "!who", group=GROUP)
    assert bot.sends() == []
    await bot.receive(SIGIL, "!who")
    assert bot.sends() == [(SIGIL, "this is sigil")]


async def test_signal_api_webhook_routes_by_account_and_dedups_with_poller(bot):
    """signal-api's RECEIVE_WEBHOOK_URL posts the raw json-rpc line. It must
    land on the receiving number's handler, and the same message arriving
    over the websocket too must only be answered once."""
    app = create_app(bot.pool.default(), loop=asyncio.get_running_loop(),
                     signal_pool=bot.pool)
    envelope = {
        "source": USER, "sourceNumber": USER, "sourceUuid": USER_UUID,
        "timestamp": 5_000, "dataMessage": {"message": "!who", "timestamp": 5_000},
    }
    client = app.test_client()
    typing = {"method": "receive", "params": {"account": ARTAUD, "envelope": {
        "source": USER, "sourceUuid": USER_UUID, "timestamp": 4_999}}}
    assert client.post("/webhook", json=typing).status_code == 200
    stranger = {"method": "receive", "params": {"account": "+15550000009",
                                                "envelope": {**envelope, "timestamp": 4_998}}}
    assert client.post("/webhook", json=stranger).status_code == 200
    rpc = {"jsonrpc": "2.0", "method": "receive",
           "params": {"account": ARTAUD, "envelope": envelope}}
    assert client.post("/webhook", json=rpc).status_code == 200
    for _ in range(100):
        if bot.sends():
            break
        await asyncio.sleep(0.01)
    assert bot.sends() == [(ARTAUD, "this is artaud")]
    # The websocket poller's copy of the same message.
    await bot.pool.for_phone(ARTAUD).handle_webhook({"envelope": envelope})
    assert bot.sends() == [(ARTAUD, "this is artaud")]


async def test_slow_send_is_not_repeated(bot, signal_api, monkeypatch):
    monkeypatch.setattr("src.signal.handler.SEND_TIMEOUT",
                        aiohttp.ClientTimeout(total=0.1, sock_connect=10))
    signal_api.delay = 0.3
    await bot.receive(SIGIL, "!who", group=GROUP)
    assert bot.sends() == [(SIGIL, "this is sigil")]


async def test_refused_send_still_raises(bot):
    handler = bot.pool.for_phone(SIGIL)
    handler.config.api_url = "http://127.0.0.1:1"
    with pytest.raises(aiohttp.ClientConnectorError):
        await handler.send_message(recipient=USER, message="hi")


async def test_fallback_dm_comes_from_the_bot_that_answered(bot, signal_api, monkeypatch):
    """Artaud's phone missed the message, so Sigil's handler takes over."""
    monkeypatch.setattr("src.signal.handler.POOL_TAKEOVER_DELAY_SEC", 0)
    signal_api.fail_groups = True
    await bot.receive(SIGIL, "!who artaud", group=GROUP)
    [(number, text)] = bot.sends()
    assert number == ARTAUD
    assert text.startswith("this is artaud") and "Replied privately" in text


async def test_only_what_reached_the_group_is_noted_for_the_model(
    bot, signal_api, monkeypatch,
):
    noted = []

    async def record_post(group_id, text, bot_id):
        noted.append((group_id, text))
    bot.dispatcher.ask_command = SimpleNamespace(record_post=record_post)
    reply = CommandResult.ok("the card")

    async def execute(self, ctx):
        return reply
    monkeypatch.setattr(WhoCommand, "execute", execute)

    await bot.receive(SIGIL, "!who", group=GROUP)
    assert [text for _, text in noted] == ["the card"]

    for reply in (
        CommandResult(text="private", dm_only=True),
        CommandResult.error("failed"),
        CommandResult(text="from ask", in_history=True),
    ):
        await bot.receive(SIGIL, "!who", group=GROUP)
    reply = CommandResult.ok("in a DM")
    await bot.receive(SIGIL, "!who")
    signal_api.fail_groups = True
    reply = CommandResult.ok("undelivered")
    await bot.receive(SIGIL, "!who", group=GROUP)
    assert len(noted) == 1


@pytest.mark.parametrize("secret", ["s3cret", "sécret"])
async def test_webhook_secret_is_accepted_in_header_or_url(bot, secret):
    app = create_app(bot.pool.default(), loop=asyncio.get_running_loop(),
                     webhook_secret=secret, signal_pool=bot.pool)
    client = app.test_client()
    typing = {"envelope": {"sourceUuid": USER_UUID, "timestamp": 1}}

    def post(**kw):
        return client.post("/webhook", json=typing, **kw).status_code

    assert post(query_string={"secret": secret}) == 200
    assert post(headers={"X-Webhook-Secret": "s3cret"}) == (200 if secret == "s3cret" else 401)
    assert post(query_string={"secret": "wrong"}) == 401
    assert post(query_string={"secret": ""}) == 401
    assert post() == 401


async def test_admin_listed_by_phone_is_recognised_by_uuid(tmp_path, monkeypatch):
    """Signal identifies senders by UUID; ADMIN_NUMBERS holds phone numbers."""
    from src.config import Config
    from src.main import create_dispatcher

    monkeypatch.setattr(  # would download the deck into data/
        "src.commands.tarot_command.ensure_deck_ready_async", lambda: None)
    config = Config(
        signal_phone_number=SIGIL, watchlist_db_path=str(tmp_path / "w.db"),
        admin_numbers=[USER, "+15559990001"],
    )
    dispatcher = create_dispatcher(SimpleNamespace(providers=[]), config)
    handler = SignalHandler(SignalConfig("http://x", SIGIL), dispatcher)
    commands = [dispatcher.commands[n] for n in ("admin", "metrics", "cache", "resolve")]

    async def hears_from(uuid, number, ts):
        await handler.handle_webhook({"envelope": {
            "source": number or uuid, "sourceNumber": number, "sourceUuid": uuid,
            "timestamp": ts, "dataMessage": {"message": "hi", "timestamp": ts},
        }})
        return {c._is_admin(uuid) for c in commands}

    assert await hears_from("stranger", "+15558887777", 1) == {False}
    assert await hears_from("no-number", None, 2) == {False}
    assert await hears_from("the-admin", USER, 3) == {True}
    assert await hears_from("the-admin", USER, 4) == {True}
    assert {c._is_admin("stranger") for c in commands} == {False}
    # Entry 0 receives the 2FA code, and nobody is listed twice.
    assert config.admin_numbers == [USER, "+15559990001", "the-admin"]
    await handler.close()

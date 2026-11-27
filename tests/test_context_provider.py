"""Per-chat provider override (contexts.bot_llm): a bot's `ask` rounds in
that chat go to the override's URL/model instead of Claude, pinned callers
ignore it, and a failing override falls back to the normal route."""

import asyncio

from werkzeug.datastructures import MultiDict

from src.admin.blueprint import _form_bot_llm
from src.contexts.policy import ContextPolicy
from src.contexts.registry import ContextRegistry
from src.llm import anthropic_backend, client as client_mod
from src.llm.client import LLMClient
from src.llm.resilience import LLMHTTPFailure
from src.llm.transcript import ActiveContext, reset_active, set_active
from tests.test_llm_persona import FakeStore

GEMINI = {"base_url": "https://gen.example/v1beta/openai/", "api_key": "g-key",
          "model": "gemini-x", "extra_body": '{"reasoning_effort": "high"}'}
GLOBAL = {"llm_enabled": True, "llm_base_url": "https://openrouter.example/v1",
          "llm_api_key": "or-key", "llm_model": "glm",
          "llm_provider_order": "relace", "llm_extra_body": '{"thinking": 1}'}


def _run(monkeypatch, *, overrides=None, purpose="ask", fail_override=False):
    posts, claude = [], []

    async def fake_post(*, url, payload, headers, **_):
        posts.append((url, payload, headers))
        if fail_override and url.startswith("https://gen.example"):
            raise LLMHTTPFailure(500, "boom")
        return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    async def fake_claude(**kw):
        claude.append(kw["model"])
        return ({"role": "assistant", "content": "claude"},
                {"prompt_tokens": 1, "completion_tokens": 1,
                 "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1,
                 "stop_reason": "end_turn"})

    monkeypatch.setattr(client_mod, "resilient_chat_post", fake_post)
    monkeypatch.setattr(anthropic_backend, "chat", fake_claude)
    store = FakeStore(global_settings=GLOBAL,
                      bot_settings={(1, "writer", "anthropic_api_key"): "sk"})
    llm = LLMClient(store, bot_id=1)
    token = set_active(ActiveContext(
        context_id=3, context_label="mms", transcript_logging_enabled=False,
        bot_id=1, group_id="g", named=True, llm=GEMINI))
    try:
        msg = asyncio.run(llm.chat_messages(
            [{"role": "user", "content": "q"}], overrides=overrides, purpose=purpose))
    finally:
        reset_active(token)
    return msg, posts, claude


def test_ask_goes_to_context_provider_not_claude(monkeypatch):
    msg, posts, claude = _run(monkeypatch)
    assert msg["content"] == "ok" and not claude
    (url, payload, headers), = posts
    assert url == "https://gen.example/v1beta/openai/chat/completions"
    assert payload["model"] == "gemini-x" and payload["reasoning_effort"] == "high"
    assert headers["Authorization"] == "Bearer g-key"
    assert "provider" not in payload and "thinking" not in payload


def test_pinned_and_side_calls_ignore_override(monkeypatch):
    _, posts, claude = _run(monkeypatch, overrides={"model": "reactor-model"})
    assert posts[0][1]["model"] == "reactor-model" and not claude
    _, posts, claude = _run(monkeypatch, purpose="summary")
    assert not posts and claude == [anthropic_backend.CHEAP_MODEL]


def test_override_failure_falls_back_to_claude(monkeypatch):
    msg, posts, claude = _run(monkeypatch, fail_override=True)
    assert msg["content"] == "claude" and claude == [anthropic_backend.WORKHORSE_MODEL]


def test_form_keeps_key_and_round_trips(tmp_path):
    base = ContextPolicy(id=1, kind="group", key="g", bot_llm={1: GEMINI})
    form = MultiDict({"bot_llm_1_base_url": GEMINI["base_url"],
                      "bot_llm_1_model": "gemini-y", "bot_llm_1_api_key": "",
                      "bot_llm_1_extra_body": ""})
    assert _form_bot_llm(form, base)[1]["api_key"] == "g-key"
    form["bot_llm_1_model"] = ""
    assert _form_bot_llm(form, base) == {}

    async def go():
        reg = ContextRegistry(str(tmp_path / "c.db"))
        pid = await reg.upsert(ContextPolicy(id=None, kind="group", key="g", bot_llm={1: GEMINI}))
        assert (await reg.get(pid)).bot_llm == {1: GEMINI}
    asyncio.run(go())


def test_edit_page_round_trip_hides_key(tmp_path):
    import threading
    from types import SimpleNamespace
    from flask import Flask
    from src.admin.blueprint import create_admin_blueprint
    from src.settings_store import SettingsStore
    from tests.test_admin_forms import _FormFields

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = lambda c: asyncio.run_coroutine_threadsafe(c, loop).result(10)
    db = str(tmp_path / "bot.db")
    reg = ContextRegistry(db)
    pid = run(reg.upsert(ContextPolicy(id=None, kind="group", key="g", bot_llm={1: GEMINI})))
    bots = SimpleNamespace(list_sync=lambda: [
        SimpleNamespace(id=1, display_name="Sigil", enabled=True, name="sigil")])
    app = Flask(__name__)
    app.secret_key = "t"
    create_admin_blueprint(app=app, password_hash=b"x", settings_store=SettingsStore(db),
                           signal_handler=None, loop=loop, admin_phone="+1",
                           context_registry=reg, bot_registry=bots)
    app.url_build_error_handlers.append(lambda *_: "#")  # MCP routes unwired
    c = app.test_client()
    with c.session_transaction() as s:
        s["authenticated"] = True
    page = c.get(f"/admin/contexts/{pid}").get_data(as_text=True)
    assert "g-key" not in page and "gemini-x" in page
    parser = _FormFields()
    parser.feed(page)
    assert c.post(f"/admin/contexts/{pid}", data=MultiDict(parser.pairs)).status_code in (200, 302)
    assert run(reg.get(pid)).bot_llm == {1: GEMINI}
    loop.call_soon_threadsafe(loop.stop)


def test_deep_think_uses_context_provider_then_falls_back(monkeypatch):
    from src.llm import deep_think as dt_mod
    from src.llm.deep_think import DeepThinkClient

    posts, claude = [], []

    async def fake_post(*, url, payload, headers, **_):
        posts.append((url, payload["model"], payload.get("reasoning_effort")))
        if fail and url.startswith("https://gen.example"):
            raise LLMHTTPFailure(500, "boom")
        return {"choices": [{"message": {"content": "deep"}}], "usage": {}}

    async def fake_claude(**kw):
        claude.append(kw["model"])
        return ({"role": "assistant", "content": "opus"},
                {"prompt_tokens": 1, "completion_tokens": 1,
                 "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1,
                 "stop_reason": "end_turn"})

    monkeypatch.setattr(dt_mod, "resilient_chat_post", fake_post)
    monkeypatch.setattr(anthropic_backend, "chat", fake_claude)
    dt = DeepThinkClient(FakeStore(bot_settings={(1, "writer", "anthropic_api_key"): "sk"}),
                         bot_id=1)
    cfg = {"base_url": "https://ds.example", "api_key": "ds", "model": "deepseek",
           "temperature": 1.0, "max_tokens": 100, "extra_body": "", "timeout": 30}
    token = set_active(ActiveContext(
        context_id=3, context_label="mms", transcript_logging_enabled=False,
        bot_id=1, group_id="g", named=True, llm=GEMINI))
    try:
        call = lambda: asyncio.run(dt._chat_call(
            [{"role": "user", "content": "q"}], tools=None, cfg=cfg,
            sender_tail="1234", group_id="g"))
        fail = False
        assert call()["content"] == "deep" and not claude
        assert posts == [("https://gen.example/v1beta/openai/chat/completions",
                          "gemini-x", "high")]
        fail = True
        assert call()["content"] == "opus"
    finally:
        reset_active(token)

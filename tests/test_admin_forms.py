"""Admin forms round-trip: submitting a page exactly as rendered must not
change any stored setting. Catches fields dropped, renamed or mis-encoded
by template rewrites (a missing text field is saved as "", a toggle that
posts the wrong value flips a flag)."""

from html.parser import HTMLParser

import pytest
from flask import Flask
from werkzeug.datastructures import MultiDict

from src.admin.blueprint import create_admin_blueprint
from src.settings_store import SettingsStore
from tests.admin_login import log_in


class _FormFields(HTMLParser):
    """Collect what a browser would submit for the page's main form."""

    def __init__(self):
        super().__init__()
        self.pairs: list[tuple[str, str]] = []
        self._in_form = False
        self._done = False
        self._select = None
        self._textarea = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        # The page's own form posts back to itself (no action); the sidebar's
        # logout form has one.
        if (tag == "form" and not self._done and (a.get("method") or "").lower() == "post"
                and not a.get("action")):
            self._in_form = True
        if not self._in_form:
            return
        name = a.get("name")
        if tag == "input" and name:
            kind = (a.get("type") or "text").lower()
            if kind in ("checkbox", "radio"):
                if "checked" in a:
                    self.pairs.append((name, a.get("value", "on")))
            elif kind not in ("submit", "button"):
                self.pairs.append((name, a.get("value", "")))
        elif tag == "select" and name:
            self._select = [name, None, None]  # name, first value, selected value
        elif tag == "option" and self._select is not None:
            value = a.get("value", "")
            if self._select[1] is None:
                self._select[1] = value
            if "selected" in a:
                self._select[2] = value
        elif tag == "textarea" and name:
            self._textarea = [name, ""]

    def handle_endtag(self, tag):
        if tag == "select" and self._select is not None:
            name, first, chosen = self._select
            self.pairs.append((name, chosen if chosen is not None else (first or "")))
            self._select = None
        elif tag == "textarea" and self._textarea is not None:
            self.pairs.append(tuple(self._textarea))
            self._textarea = None
        elif tag == "form" and self._in_form:
            self._in_form = False
            self._done = True

    def handle_data(self, data):
        if self._textarea is not None:
            self._textarea[1] += data


@pytest.fixture
def admin(tmp_path):
    store = SettingsStore(str(tmp_path / "s.db"))
    app = Flask(__name__)
    app.secret_key = "t"
    create_admin_blueprint(app=app, password_hash=b"x", settings_store=store,
                           signal_handler=None, loop=None, admin_phone="+1")
    client = app.test_client()
    log_in(client)
    return store, client


def _submitted(html):
    parser = _FormFields()
    parser.feed(html)
    return MultiDict(parser.pairs)


def _resubmit(client, path):
    page = client.get(path)
    assert page.status_code == 200
    resp = client.post(path, data=_submitted(page.get_data(as_text=True)))
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert 'class="error' not in body.split("<main")[-1], body[:2000]
    return body


SEEDED = {
    "llm_enabled": True,
    "llm_base_url": "https://openrouter.ai/api/v1",
    "llm_model": "z-ai/glm-5.3-flash",
    "llm_api_key": "sk-secret-llm",
    "llm_temperature": 1.0,
    "llm_max_tokens": 16000,
    "llm_system_prompt": "You are Sigil.",
    "llm_extra_body": '{"thinking": {"type": "enabled"}}',
    "llm_provider_order": "relace, streamlake/fp8",
    "llm_provider_only": True,
    "llm_provider_sort": "latency",
    "reactor_enabled": True,
    "reactor_model": "deepseek/deepseek-v4.1-flash",
    "natural_response_enabled": False,
    "deep_think_enabled": True,
    "deep_think_api_key": "sk-secret-dt",
    "deep_think_model": "deepseek-flash",
    "deep_think_max_tool_rounds": 60,
    "deep_think_caps_enabled": False,
    "jev_enabled": False,
    "wsb_subreddit": "wallstreetbets",
    "wsb_indexable": False,
    "bot_name": "Sigil",
}


@pytest.mark.parametrize("path", ["/admin/llm", "/admin/settings"])
def test_resubmitting_a_page_changes_nothing(admin, path):
    store, client = admin
    for key, value in SEEDED.items():
        store.set(key, value)
    before = dict(store.all())
    body = _resubmit(client, path)
    after = dict(store.all())
    # Unset keys may be written with the default the page displays (as they
    # always were); anything already stored must come back unchanged.
    changed = {k: (v, after.get(k)) for k, v in before.items() if after.get(k) != v}
    assert not changed
    for secret in ("sk-secret-llm", "sk-secret-dt"):
        assert secret not in body


def test_settings_page_offers_no_field_that_only_works_from_env(admin):
    """Config reads these from the environment, so a field here would say
    "Saved" and change nothing."""
    _store, client = admin
    body = client.get("/admin/settings").get_data(as_text=True)
    for key in ("command_prefix", "admin_numbers", "webhook_secret", "MASSIVE_PRO",
                "ALPHAVANTAGE_API_KEY", "POLYGON_API_KEY", "FINNHUB_API_KEY",
                "TWELVEDATA_API_KEY", "FRED_API_KEY"):
        assert f'name="{key}"' not in body
    assert ".env" in body


def test_llm_toggles_turn_off_and_on(admin):
    """A switched-off toggle must save False, including JEV, whose keys are
    skipped when absent from the form."""
    store, client = admin
    for key in ("llm_provider_only", "reactor_enabled", "jev_enabled"):
        store.set(key, True)
    page = client.get("/admin/llm")
    parser = _FormFields()
    parser.feed(page.get_data(as_text=True))
    off = {"llm_provider_only", "reactor_enabled", "jev_enabled"}
    pairs = [(k, v) for k, v in parser.pairs if not (k in off and v == "true")]
    client.post("/admin/llm", data=MultiDict(pairs))
    assert all(store.get(k) is False for k in off)


def test_llm_page_error_saves_nothing_and_keeps_what_was_typed(admin):
    store, client = admin
    store.set("llm_system_prompt", "old prompt")
    store.set("reactor_enabled", True)
    before = dict(store.all())
    data = _submitted(client.get("/admin/llm").get_data(as_text=True))
    data["llm_base_url"] = "http://host:11434/v1"  # refused: single-word host
    data["llm_model"] = "new-model"
    data["llm_system_prompt"] = "new prompt"
    data["llm_api_key"] = "sk-typed"
    data.setlist("reactor_enabled", ["false"])
    body = client.post("/admin/llm", data=data).get_data(as_text=True)
    assert "Nothing was saved" in body
    assert dict(store.all()) == before
    shown = _submitted(body)
    assert shown["llm_system_prompt"] == "new prompt"
    assert shown["llm_model"] == "new-model"
    assert shown["reactor_enabled"] == "false"
    assert "sk-typed" not in body


def test_settings_page_error_saves_nothing_and_keeps_what_was_typed(admin):
    store, client = admin
    store.set("bot_name", "Sigil")
    data = _submitted(client.get("/admin/settings").get_data(as_text=True))
    data["bot_name"] = "Oracle"
    data["wsb_redlib_base_url"] = "http://redlib"
    data.setlist("wsb_indexable", ["false"])
    body = client.post("/admin/settings", data=data).get_data(as_text=True)
    assert "Nothing was saved" in body
    assert store.all() == {"bot_name": "Sigil"}
    shown = _submitted(body)
    assert shown["bot_name"] == "Oracle"
    assert shown["wsb_indexable"] == "false"


def test_blank_wsb_settings_fall_back_to_defaults(tmp_path):
    """The settings page saves blank text fields as ""; the digest must read
    that as "use the default", not crawl an empty URL."""
    from src.wsb import service

    store = SettingsStore(str(tmp_path / "w.db"))
    for key in ("wsb_redlib_base_url", "wsb_subreddit", "wsb_public_base_url", "wsb_user_agent"):
        store.set(key, "")
    svc = service.WSBDigestService.__new__(service.WSBDigestService)
    svc.settings = store
    cfg = svc._cfg()
    assert cfg["base_url"] == service.DEFAULT_BASE_URL
    assert cfg["subreddit"] == service.DEFAULT_SUBREDDIT
    assert cfg["public_base_url"] == service.DEFAULT_PUBLIC_BASE_URL
    assert cfg["user_agent"] == service.DEFAULT_USER_AGENT
    assert cfg["indexable"] is True


def test_unchosen_history_turns_are_dropped_once(tmp_path):
    """The LLM page used to store its unenforced default on every save."""
    store = SettingsStore(str(tmp_path / "s.db"))
    store.set("llm_history_turns", 6)
    store.drop_unchosen_history_turns()
    assert store.get("llm_history_turns") is None
    store.set("llm_history_turns", 6)
    store.drop_unchosen_history_turns()
    assert store.get("llm_history_turns") == 6

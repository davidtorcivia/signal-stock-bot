"""Admin login: password, the DMed 2FA code, and server-side sessions."""

import asyncio
import re
import threading

import bcrypt
import pytest
from flask import Flask

from src.admin import auth
from src.admin.blueprint import create_admin_blueprint
from src.settings_store import SettingsStore

PASSWORD = "correct horse battery"
PASSWORD_HASH = bcrypt.hashpw(PASSWORD.encode(), bcrypt.gensalt(rounds=4))


class _Signal:
    def __init__(self):
        self.codes = []

    async def send_message(self, *, recipient, message):
        self.codes.append(re.search(r"\d{6}", message).group())


@pytest.fixture
def admin(tmp_path):
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    signal = _Signal()
    app = Flask(__name__)
    app.secret_key = "t"
    create_admin_blueprint(app=app, password_hash=PASSWORD_HASH,
                           settings_store=SettingsStore(str(tmp_path / "s.db")),
                           signal_handler=signal, loop=loop, admin_phone="+1")
    yield app, signal
    loop.call_soon_threadsafe(loop.stop)


def _post(client, path, **data):
    client.get(path)
    with client.session_transaction() as s:
        data["csrf_token"] = s["csrf_token"]
    return client.post(path, data=data)


def _password_step(client):
    return _post(client, "/admin/login", password=PASSWORD)


def _log_in(client, signal):
    _password_step(client)
    return _post(client, "/admin/2fa", code=signal.codes[-1])


def _wrong(code):
    return "000000" if code != "000000" else "111111"


def _cookie(client):
    return client.get_cookie("session").value


def test_login_with_the_code_opens_the_admin_pages(admin):
    app, signal = admin
    client = app.test_client()
    assert client.get("/admin/settings").status_code == 302
    assert _log_in(client, signal).location.endswith("/admin/")
    page = client.get("/admin/settings")
    assert page.status_code == 200
    assert "Log out" in page.get_data(as_text=True)


def test_the_cookie_carries_nothing_derived_from_the_code(admin):
    app, signal = admin
    client = app.test_client()
    _password_step(client)
    with client.session_transaction() as s:
        first = dict(s)
    assert set(first) == {"csrf_token", "pending_2fa"}
    assert len(signal.codes) == 1


def test_replaying_the_cookie_does_not_reset_the_attempt_count(admin):
    app, signal = admin
    client = app.test_client()
    _password_step(client)
    client.get("/admin/2fa")
    original = _cookie(client)
    with client.session_transaction() as s:
        token = s["csrf_token"]
    for _ in range(auth.TWOFA_MAX_ATTEMPTS):
        client.set_cookie("session", original)
        client.post("/admin/2fa", data={"csrf_token": token, "code": _wrong(signal.codes[-1])})
    client.set_cookie("session", original)
    resp = client.post("/admin/2fa", data={"csrf_token": token, "code": signal.codes[-1]})
    assert resp.location.endswith("/admin/login")
    assert client.get("/admin/settings").status_code == 302


def test_a_code_works_once(admin):
    app, signal = admin
    client = app.test_client()
    _password_step(client)
    client.get("/admin/2fa")
    original = _cookie(client)
    with client.session_transaction() as s:
        token = s["csrf_token"]
    data = {"csrf_token": token, "code": signal.codes[-1]}
    assert client.post("/admin/2fa", data=data).location.endswith("/admin/")
    other = app.test_client()
    other.set_cookie("session", original)
    assert other.post("/admin/2fa", data=data).location.endswith("/admin/login")


def test_an_expired_code_is_refused(admin, monkeypatch):
    app, signal = admin
    monkeypatch.setattr(auth, "TWOFA_TTL_SECONDS", -1)
    client = app.test_client()
    assert _log_in(client, signal).location.endswith("/admin/login")


def test_starting_over_does_not_give_unlimited_guesses(admin):
    app, signal = admin
    client = app.test_client()
    for _ in range(auth.LOGIN_RATE_LIMIT):
        _password_step(client)
        _post(client, "/admin/2fa", code=_wrong(signal.codes[-1]))
    resp = _password_step(client)
    assert "Too many attempts" in resp.get_data(as_text=True)
    assert len(signal.codes) == auth.LOGIN_RATE_LIMIT


def test_a_copied_cookie_stops_working_after_logout(admin):
    app, signal = admin
    client = app.test_client()
    _log_in(client, signal)
    client.get("/admin/settings")
    copied = _cookie(client)
    with client.session_transaction() as s:
        token = s["csrf_token"]
    thief = app.test_client()
    thief.set_cookie("session", copied)
    assert thief.get("/admin/settings").status_code == 200
    client.post("/admin/logout", data={"csrf_token": token})
    thief.set_cookie("session", copied)
    assert thief.get("/admin/settings").status_code == 302


def test_a_session_ends_after_its_lifetime(admin, monkeypatch):
    app, signal = admin
    client = app.test_client()
    _log_in(client, signal)
    assert client.get("/admin/settings").status_code == 200
    monkeypatch.setattr(auth, "SESSION_LIFETIME_SECONDS", 0)
    assert client.get("/admin/settings").status_code == 302


def test_logging_out_ends_an_open_live_feed(admin):
    app, signal = admin
    client = app.test_client()
    _log_in(client, signal)
    client.get("/admin/settings")
    with client.session_transaction() as s:
        token = s["csrf_token"]
    feed = iter(client.get("/admin/live/stream", buffered=False).response)
    assert b"connected" in next(feed)
    client.post("/admin/logout", data={"csrf_token": token})
    assert next(feed, None) is None

"""
Session / password / Signal-delivered 2FA plumbing for the admin UI.

Flow:
  POST /admin/login  (password)
    → validates bcrypt hash
    → generates 6-digit code, keeps it in memory, DMs it to admin phone
  POST /admin/2fa    (code)
    → verifies code, starts a server-side session
  POST /admin/logout → ends that session

The cookie only ever holds random ids. Flask session cookies are signed but
readable, and an old copy stays valid, so codes, attempt counts and login
state live in AdminSessions. That is per process: a restart logs admins out,
and it relies on gunicorn running one worker.
"""

import asyncio
import hmac
import logging
import secrets
import threading
import time
from collections import defaultdict
from functools import wraps
from typing import Callable, Optional

import bcrypt
from flask import (
    Blueprint,
    current_app,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

logger = logging.getLogger(__name__)


LOGIN_RATE_LIMIT = 5       # attempts
LOGIN_RATE_WINDOW = 900    # 15 min
TWOFA_MAX_ATTEMPTS = 5
TWOFA_TTL_SECONDS = 300    # 5 min
SESSION_LIFETIME_SECONDS = 12 * 3600


class LoginRateLimiter:
    """Per-IP login attempt counter."""

    def __init__(self, limit: int = LOGIN_RATE_LIMIT, window: int = LOGIN_RATE_WINDOW):
        self.limit = limit
        self.window = window
        self._attempts: dict[str, list[float]] = defaultdict(list)

    def check(self, ip: str) -> tuple[bool, int]:
        now = time.time()
        cutoff = now - self.window
        self._attempts[ip] = [t for t in self._attempts[ip] if t > cutoff]
        if len(self._attempts[ip]) >= self.limit:
            oldest = self._attempts[ip][0]
            return False, int(oldest + self.window - now) + 1
        return True, 0

    def record(self, ip: str) -> None:
        self._attempts[ip].append(time.time())

    def reset(self, ip: str) -> None:
        self._attempts.pop(ip, None)


def _generate_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


class AdminSessions:
    """Pending 2FA codes and logged-in sessions, keyed by random id."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}
        self._active: dict[str, float] = {}

    def issue_code(self) -> tuple[str, str]:
        """Return (pending id for the cookie, code to send)."""
        now = time.time()
        pending_id, code = secrets.token_urlsafe(32), _generate_code()
        with self._lock:
            self._pending = {k: p for k, p in self._pending.items() if p["expires"] > now}
            self._pending[pending_id] = {
                "code": code, "expires": now + TWOFA_TTL_SECONDS, "attempts": 0,
            }
        return pending_id, code

    def has_pending(self, pending_id: Optional[str]) -> bool:
        with self._lock:
            entry = self._pending.get(pending_id)
            return entry is not None and entry["expires"] > time.time()

    def redeem(self, pending_id: Optional[str], submitted: str) -> bool:
        """True once for the right code. The last allowed miss kills the code."""
        with self._lock:
            entry = self._pending.get(pending_id)
            if entry is None or entry["expires"] <= time.time():
                return False
            if hmac.compare_digest(submitted.encode(), entry["code"].encode()):
                del self._pending[pending_id]
                return True
            entry["attempts"] += 1
            if entry["attempts"] >= TWOFA_MAX_ATTEMPTS:
                del self._pending[pending_id]
            return False

    def start(self) -> str:
        now = time.time()
        sid = secrets.token_urlsafe(32)
        with self._lock:
            self._active = {k: t for k, t in self._active.items()
                            if now - t < SESSION_LIFETIME_SECONDS}
            self._active[sid] = now
        return sid

    def is_active(self, sid: Optional[str]) -> bool:
        with self._lock:
            started = self._active.get(sid)
        return started is not None and time.time() - started < SESSION_LIFETIME_SECONDS

    def end(self, sid: Optional[str]) -> None:
        with self._lock:
            self._active.pop(sid, None)


def _client_ip() -> str:
    # request.remote_addr is proxy-aware when ProxyFix is used.
    return request.remote_addr or "unknown"


def csrf_token() -> str:
    """Return the per-session CSRF token, creating it if missing."""
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def verify_csrf() -> bool:
    sent = request.form.get("csrf_token", "")
    expected = session.get("csrf_token", "")
    return bool(sent) and bool(expected) and secrets.compare_digest(sent, expected)


def is_logged_in() -> bool:
    return current_app.extensions["admin_sessions"].is_active(session.get("sid"))


def admin_required(fn: Callable) -> Callable:
    """Redirect unauthenticated users to the login page."""

    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not is_logged_in():
            return redirect(url_for("admin.login"))
        return fn(*args, **kwargs)

    return wrapped


def register_auth_routes(
    bp: Blueprint,
    *,
    sessions: AdminSessions,
    password_hash: bytes,
    signal_handler,
    loop: asyncio.AbstractEventLoop,
    admin_phone: str,
) -> LoginRateLimiter:
    rate_limiter = LoginRateLimiter()

    @bp.route("/login", methods=["GET", "POST"])
    def login():
        if is_logged_in():
            return redirect(url_for("admin.dashboard"))

        error = None
        if request.method == "POST":
            if not verify_csrf():
                error = "Session expired, please reload and try again."
            else:
                ip = _client_ip()
                allowed, retry_after = rate_limiter.check(ip)
                if not allowed:
                    error = f"Too many attempts. Try again in {retry_after}s."
                else:
                    pw = request.form.get("password", "").encode()
                    if pw and bcrypt.checkpw(pw, password_hash):
                        # Every code sent costs an IP login slot until one
                        # is entered correctly. Otherwise someone with the
                        # password could guess a few times, log in again for
                        # a fresh code, and never run out of guesses.
                        rate_limiter.record(ip)
                        session["pending_2fa"], code = sessions.issue_code()
                        _dispatch_2fa_code(code, signal_handler, loop, admin_phone)
                        return redirect(url_for("admin.twofa"))
                    rate_limiter.record(ip)
                    logger.warning(f"Admin login failed from {ip}")
                    error = "Incorrect password."

        return render_template("login.html", error=error, csrf_token=csrf_token())

    @bp.route("/2fa", methods=["GET", "POST"])
    def twofa():
        if is_logged_in():
            return redirect(url_for("admin.dashboard"))
        pending_id = session.get("pending_2fa")
        if not sessions.has_pending(pending_id):
            session.pop("pending_2fa", None)
            return redirect(url_for("admin.login"))

        error = None
        if request.method == "POST":
            if not verify_csrf():
                error = "Session expired, please reload and try again."
            elif sessions.redeem(pending_id, request.form.get("code", "").strip()):
                session.pop("pending_2fa", None)
                session["sid"] = sessions.start()
                rate_limiter.reset(_client_ip())
                logger.info(f"Admin session started from {_client_ip()}")
                return redirect(url_for("admin.dashboard"))
            elif sessions.has_pending(pending_id):
                error = "Incorrect code."
            else:
                error = "Too many attempts. Start over."

        return render_template("twofa.html", error=error, csrf_token=csrf_token())

    @bp.route("/logout", methods=["POST"])
    def logout():
        if verify_csrf():
            sessions.end(session.get("sid"))
            session.clear()
        return redirect(url_for("admin.login"))

    return rate_limiter


def _dispatch_2fa_code(
    code: str,
    signal_handler,
    loop: asyncio.AbstractEventLoop,
    admin_phone: str,
) -> None:
    """Fire-and-wait DM of the 2FA code via the Signal handler."""
    msg = f"Admin login code: {code}\nValid for 5 minutes."
    try:
        future = asyncio.run_coroutine_threadsafe(
            signal_handler.send_message(recipient=admin_phone, message=msg),
            loop,
        )
        future.result(timeout=15)
    except Exception as e:
        logger.error(f"Failed to DM 2FA code to admin: {e}")

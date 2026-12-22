"""Log a Flask test client into the admin pages without the 2FA round trip."""


def log_in(client, **session_values):
    with client.session_transaction() as s:
        s["sid"] = client.application.extensions["admin_sessions"].start()
        s.update(session_values)

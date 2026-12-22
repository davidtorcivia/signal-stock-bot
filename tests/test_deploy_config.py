"""docker-compose.yml and requirements.txt settings a rebuild depends on."""

from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
SERVICES = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def test_signal_api_posts_with_the_webhook_secret():
    [url] = [e for e in SERVICES["signal-api"]["environment"]
             if e.startswith("RECEIVE_WEBHOOK_URL=")]
    assert url.endswith("/webhook?secret=${WEBHOOK_SECRET:-}")


def test_container_logs_are_bounded():
    for name, service in SERVICES.items():
        options = service["logging"]["options"]
        assert {"max-size", "max-file"} <= options.keys(), name
    assert "LOG_LEVEL=debug" not in SERVICES["signal-api"]["environment"]


def test_core_packages_stay_on_their_major_version():
    reqs = (ROOT / "requirements.txt").read_text().splitlines()
    for name in ("flask", "aiohttp", "websockets", "pandas", "numpy", "gunicorn", "mcp"):
        [line] = [r for r in reqs if r.startswith(f"{name}>=")]
        assert ",<" in line

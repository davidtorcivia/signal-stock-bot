"""docker-compose.yml and requirements.txt settings a rebuild depends on."""

from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
SERVICES = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def test_signal_api_posts_with_the_webhook_secret():
    [url] = [e for e in SERVICES["signal-api"]["environment"]
             if e.startswith("RECEIVE_WEBHOOK_URL=")]
    assert url.endswith("/webhook?secret=${WEBHOOK_SECRET:-}")

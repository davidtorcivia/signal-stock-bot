#!/usr/bin/env python3
"""Seed the feedback archive from what the rolling tables still hold.

conversation_turns and group_messages only keep the last couple of days;
the live DB and each snapshot under data/backups/ hold a different
window. This copies the archived bot's exchanges (Artaud by default) into
archive_messages in the target DB, with the same filter as live capture
(see src/feedback_archive.py): his replies, the messages they answered,
and the follow-ups inside the window after each reply.

    python scripts/backfill_archive.py data/watchlist.db [SOURCE.db ...] \\
        [--bots=artaud[,slug...]] [--apply]

With no SOURCE it reads the target itself plus data/backups/*.db next to
it. Sources are opened read-only. Bot slugs are looked up in the target's
bots table. Without --apply everything runs in one transaction and rolls
back, printing what would change.

Idempotent: a message already archived (from another snapshot, from the
other rolling table, or captured live) is skipped or has its missing
fields filled in, so re-running only adds what's new. Backfilled bot rows
have no Signal timestamp (the rolling tables never stored the sent one),
so reactions can't be linked to them; there are no historical reactions
to link anyway.
"""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feedback_archive import (  # noqa: E402
    archive_slugs,
    backfill,
    ensure_schema,
)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    apply = "--apply" in sys.argv[1:]
    bots_arg = next(
        (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--bots=")),
        None,
    )
    slugs = archive_slugs(bots_arg)
    target = Path(args[0])
    sources = [Path(a) for a in args[1:]] or (
        [target] + sorted((target.parent / "backups").glob("*.db"))
    )
    conn = sqlite3.connect(target, timeout=30)
    conn.execute("BEGIN IMMEDIATE")
    try:
        ensure_schema(conn)
        bot_ids = [
            r[0] for r in conn.execute(
                f"SELECT id FROM bots WHERE slug IN ({','.join('?' for _ in slugs)})",
                slugs,
            )
        ]
        if not bot_ids:
            print(f"no bots named {slugs} in {target}")
            conn.rollback()
            return 1
        print(f"bots {slugs} -> ids {bot_ids}; sources: "
              + ", ".join(s.name for s in sources))
        before = conn.execute("SELECT COUNT(*) FROM archive_messages").fetchone()[0]
        stats = backfill(conn, sources, bot_ids)
        print(
            f"{stats['staged']} distinct messages in the snapshots, "
            f"{stats['selected']} selected ({stats['replies']} replies): "
            f"{stats['inserted']} new, {stats['merged']} folded into an "
            f"existing copy, {stats['duplicate']} already archived"
        )
        after = conn.execute("SELECT COUNT(*) FROM archive_messages").fetchone()[0]
        bots = conn.execute(
            "SELECT bot_id, COUNT(*) FROM archive_messages "
            "WHERE role = 'bot' GROUP BY bot_id ORDER BY bot_id"
        ).fetchall()
        print(f"archive_messages: {before} -> {after}")
        print("bot rows by bot_id: " + ", ".join(f"{b}={n}" for b, n in bots))
    except Exception:
        conn.rollback()
        raise
    if apply:
        conn.commit()
        print("applied")
    else:
        conn.rollback()
        print("dry run, rolled back (pass --apply to write)")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

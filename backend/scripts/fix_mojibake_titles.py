# -*- coding: utf-8 -*-
"""Repair double-encoded (UTF-8 read as Latin-1/CP1252) video titles in videos_content.

Usage:
    python scripts/fix_mojibake_titles.py            # dry run, prints what would change
    python scripts/fix_mojibake_titles.py --apply    # writes a JSON backup, then updates rows
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io.database import db  # noqa: E402

MOJIBAKE = re.compile(r"(Ã|Æ|Ä|áº|á»)")


def repair(text: str):
    """Return the repaired string, or None if it cannot be repaired safely."""
    for codec in ("latin-1", "cp1252"):
        try:
            fixed = text.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if fixed != text and not MOJIBAKE.search(fixed):
            return fixed
    return None


def main() -> None:
    apply = "--apply" in sys.argv
    rows = db.execute(
        "SELECT video_id, title FROM videos_content WHERE title ~ '(Ã|Æ|áº|á»)'", fetch=True
    ) or []
    labels = {
        r["video_id"]: r["label"] for r in (db.execute(
            "SELECT video_id, label FROM videos_meta WHERE video_id = ANY(%s)",
            ([r["video_id"] for r in rows],), fetch=True,
        ) or [])
    }
    changes, skipped = [], []
    for r in rows:
        fixed = repair(r["title"] or "")
        item = {"video_id": r["video_id"], "label": labels.get(r["video_id"]), "old": r["title"], "new": fixed}
        (changes if fixed else skipped).append(item)

    for c in changes:
        print(f"[fix] label={c['label']!s:12} {c['new'][:70]}")
    for s in skipped:
        print(f"[skip] {s['video_id']} {s['old'][:70]!r}")
    print(f"total={len(rows)} fixable={len(changes)} skipped={len(skipped)}")

    if not apply or not changes:
        return
    backup = Path(__file__).resolve().parents[1] / f"mojibake_titles_backup_{datetime.now():%Y%m%d_%H%M%S}.json"
    backup.write_text(json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"backup written: {backup}")
    for c in changes:
        db.execute("UPDATE videos_content SET title = %s WHERE video_id = %s", (c["new"], c["video_id"]))
    print(f"updated {len(changes)} rows")


if __name__ == "__main__":
    main()

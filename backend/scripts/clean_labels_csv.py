#!/usr/bin/env python3
"""Clean raw labels.csv by keeping only valid labeled video sample rows."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO_ROOT / "data" / "raw" / "labels.csv"
LABELS = {"Aggressive", "Safe", "Sexual", "Superstition"}
FIELDNAMES = ("filename", "title", "link", "category_real", "speech2text")


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def normalize_path(value: str) -> str:
    path = value.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def valid_sample(row: dict[str, str]) -> bool:
    filename = normalize_path(row.get("filename") or "")
    label = (row.get("category_real") or row.get("label") or "").strip()
    parts = Path(filename).parts
    return (
        len(parts) == 2
        and parts[0] in LABELS
        and label in LABELS
        and filename.lower().endswith(".mp4")
    )


def clean_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    cleaned = []
    for row in rows:
        if not valid_sample(row):
            continue
        cleaned.append(
            {
                "filename": normalize_path(row.get("filename") or ""),
                "title": (row.get("title") or "").strip(),
                "link": (row.get("link") or "").strip(),
                "category_real": (row.get("category_real") or row.get("label") or "").strip(),
                "speech2text": (row.get("speech2text") or row.get("transcript") or "").strip(),
            }
        )
    return cleaned


def write_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean data/raw/labels.csv in place.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--backup",
        type=Path,
        help="Optional backup path before replacing the CSV.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    csv_path = args.csv.resolve()
    rows = read_rows(csv_path)
    cleaned = clean_rows(rows)

    if args.backup:
        args.backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(csv_path, args.backup)

    write_rows(csv_path, cleaned)
    print(f"Raw rows: {len(rows)}")
    print(f"Cleaned rows: {len(cleaned)}")
    if args.backup:
        print(f"Backup: {args.backup}")
    print(f"Replaced: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

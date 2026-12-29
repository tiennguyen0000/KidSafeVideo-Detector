#!/usr/bin/env python3
"""Check consistency between raw video files and the labels CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO_ROOT / "data" / "raw" / "labels.csv"
DEFAULT_VIDEOS_DIR = REPO_ROOT / "data" / "raw" / "videos"


def normalize_csv_path(value: str) -> str:
    path = value.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]

    prefixes = (
        "data/raw/videos/",
        "raw/videos/",
        "videos/",
    )
    for prefix in prefixes:
        if path.startswith(prefix):
            return path[len(prefix) :]
    return path


def top_level_label(relative_path: str) -> str:
    parts = Path(relative_path).parts
    return parts[0] if len(parts) > 1 else ""


def duplicate_values(values: list[str], include_empty: bool = False) -> dict[str, int]:
    filtered = [value for value in values if include_empty or value]
    return {
        value: count
        for value, count in sorted(Counter(filtered).items())
        if count > 1
    }


def duplicate_groups_by_basename(paths: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        groups[Path(path).name].append(path)
    return {
        basename: sorted(group)
        for basename, group in sorted(groups.items())
        if len(group) > 1
    }


def read_label_rows(csv_path: Path) -> tuple[list[dict[str, str]], str]:
    encodings = ("utf-8-sig", "cp1258", "cp1252")
    last_error: UnicodeDecodeError | None = None

    for encoding in encodings:
        try:
            with csv_path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                return [dict(row) for row in reader], encoding
        except UnicodeDecodeError as error:
            last_error = error

    if last_error:
        best = min(
            (
                (
                    csv_path.read_text(encoding=encoding, errors="replace").count("\ufffd"),
                    encoding,
                )
                for encoding in encodings
            ),
            key=lambda item: item[0],
        )
        encoding = best[1]
        with csv_path.open(
            "r", encoding=encoding, errors="replace", newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            return [dict(row) for row in reader], f"{encoding} (errors=replace)"

    raise RuntimeError(f"Could not read CSV: {csv_path}")


def collect_video_files(videos_dir: Path) -> tuple[list[str], list[str]]:
    video_files: list[str] = []
    non_mp4_files: list[str] = []

    for path in videos_dir.rglob("*"):
        if not path.is_file():
            continue
        relative_path = path.relative_to(videos_dir).as_posix()
        if path.suffix.lower() == ".mp4":
            video_files.append(relative_path)
        else:
            non_mp4_files.append(relative_path)

    return sorted(video_files), sorted(non_mp4_files)


def build_report(csv_path: Path, videos_dir: Path) -> dict[str, Any]:
    rows, csv_encoding = read_label_rows(csv_path)
    video_files, non_mp4_files = collect_video_files(videos_dir)
    disk_files = set(video_files)
    disk_labels = {top_level_label(path) for path in video_files if top_level_label(path)}

    csv_entries: list[dict[str, Any]] = []
    malformed_rows: list[dict[str, Any]] = []
    filenames: list[str] = []
    links: list[str] = []
    empty_filename_rows: list[int] = []
    empty_link_rows: list[int] = []
    label_path_mismatches: list[dict[str, Any]] = []

    for index, row in enumerate(rows, start=2):
        filename = normalize_csv_path(row.get("filename", ""))
        label = (row.get("category_real") or row.get("label") or "").strip()
        link = (row.get("link") or "").strip()
        parent_label = top_level_label(filename)
        row_is_sample = (
            bool(filename)
            and filename.lower().endswith(".mp4")
            and parent_label in disk_labels
            and label in disk_labels
        )

        if not filename:
            empty_filename_rows.append(index)
        if not link:
            empty_link_rows.append(index)

        if not row_is_sample:
            malformed_rows.append(
                {
                    "row": index,
                    "filename": filename,
                    "category_real": label,
                    "path_label": parent_label,
                    "reason": "not a valid labeled .mp4 sample row",
                }
            )
            continue

        if filename:
            filenames.append(filename)
        links.append(link)

        if filename and label and parent_label and label != parent_label:
            label_path_mismatches.append(
                {
                    "row": index,
                    "filename": filename,
                    "category_real": label,
                    "path_label": parent_label,
                }
            )

        csv_entries.append(
            {
                "row": index,
                "filename": filename,
                "category_real": label,
                "path_label": parent_label,
                "link": link,
            }
        )

    csv_filenames = set(filenames)
    lower_to_disk = defaultdict(list)
    for relative_path in video_files:
        lower_to_disk[relative_path.lower()].append(relative_path)

    missing_files = sorted(csv_filenames - disk_files)
    extra_files = sorted(disk_files - csv_filenames)
    case_mismatches = []
    for filename in missing_files:
        matches = [
            match
            for match in lower_to_disk.get(filename.lower(), [])
            if match != filename
        ]
        if matches:
            case_mismatches.append({"csv": filename, "disk_matches": matches})

    duplicate_filenames = duplicate_values(filenames)
    duplicate_csv_basenames = duplicate_groups_by_basename(filenames)
    duplicate_disk_basenames = duplicate_groups_by_basename(video_files)
    duplicate_links = duplicate_values(links)

    csv_label_counts = Counter(entry["category_real"] for entry in csv_entries)
    csv_path_label_counts = Counter(entry["path_label"] for entry in csv_entries)
    disk_label_counts = Counter(top_level_label(path) for path in video_files)

    labels = sorted((set(csv_label_counts) | set(csv_path_label_counts) | set(disk_label_counts)) - {""})

    by_label = {}
    for label in labels:
        label_csv = sorted(
            entry["filename"]
            for entry in csv_entries
            if entry["path_label"] == label and entry["filename"]
        )
        label_disk = sorted(
            path for path in video_files if top_level_label(path) == label
        )
        label_csv_set = set(label_csv)
        label_disk_set = set(label_disk)
        by_label[label] = {
            "csv_category_real_count": csv_label_counts[label],
            "csv_path_count": len(label_csv),
            "disk_mp4_count": len(label_disk),
            "missing_count": len(label_csv_set - label_disk_set),
            "extra_count": len(label_disk_set - label_csv_set),
        }

    return {
        "csv_path": str(csv_path),
        "csv_encoding": csv_encoding,
        "videos_dir": str(videos_dir),
        "totals": {
            "csv_rows": len(rows),
            "valid_csv_sample_rows": len(csv_entries),
            "malformed_csv_rows": len(malformed_rows),
            "csv_unique_filenames": len(csv_filenames),
            "disk_mp4_files": len(video_files),
            "difference_disk_minus_csv_rows": len(video_files) - len(rows),
            "difference_disk_minus_valid_csv_sample_rows": len(video_files)
            - len(csv_entries),
            "non_mp4_files": len(non_mp4_files),
            "empty_filename_rows": len(empty_filename_rows),
            "empty_link_rows": len(empty_link_rows),
            "duplicate_filenames": len(duplicate_filenames),
            "duplicate_csv_basenames": len(duplicate_csv_basenames),
            "duplicate_disk_basenames": len(duplicate_disk_basenames),
            "duplicate_links": len(duplicate_links),
            "missing_files": len(missing_files),
            "extra_files": len(extra_files),
            "case_mismatches": len(case_mismatches),
            "label_path_mismatches": len(label_path_mismatches),
        },
        "by_label": by_label,
        "malformed_rows": malformed_rows,
        "empty_filename_rows": empty_filename_rows,
        "empty_link_rows": empty_link_rows,
        "duplicate_filenames": duplicate_filenames,
        "duplicate_csv_basenames": duplicate_csv_basenames,
        "duplicate_disk_basenames": duplicate_disk_basenames,
        "duplicate_links": duplicate_links,
        "missing_files": missing_files,
        "extra_files": extra_files,
        "case_mismatches": case_mismatches,
        "label_path_mismatches": label_path_mismatches,
        "non_mp4_files": non_mp4_files,
    }


def print_report(report: dict[str, Any], show: int) -> None:
    totals = report["totals"]

    print("=== Dataset consistency report ===")
    print(f"CSV: {report['csv_path']}")
    print(f"CSV encoding: {report['csv_encoding']}")
    print(f"Videos dir: {report['videos_dir']}")
    print()
    print(f"CSV rows: {totals['csv_rows']}")
    print(f"Valid CSV sample rows: {totals['valid_csv_sample_rows']}")
    print(f"Malformed CSV rows: {totals['malformed_csv_rows']}")
    print(f"CSV unique filenames: {totals['csv_unique_filenames']}")
    print(f"Disk .mp4 files: {totals['disk_mp4_files']}")
    print(f"Disk - raw CSV rows: {totals['difference_disk_minus_csv_rows']:+d}")
    print(
        "Disk - valid CSV sample rows: "
        f"{totals['difference_disk_minus_valid_csv_sample_rows']:+d}"
    )
    print(f"Non-.mp4 files: {totals['non_mp4_files']}")
    print()
    print("By label:")
    print("  label          csv_label  csv_path  disk_mp4  missing  extra")
    for label, counts in report["by_label"].items():
        print(
            f"  {label:<14}"
            f"{counts['csv_category_real_count']:>9}"
            f"{counts['csv_path_count']:>10}"
            f"{counts['disk_mp4_count']:>10}"
            f"{counts['missing_count']:>9}"
            f"{counts['extra_count']:>7}"
        )
    print()
    print("Issues:")
    print(f"  malformed CSV rows: {totals['malformed_csv_rows']}")
    print(f"  empty filename rows: {totals['empty_filename_rows']}")
    print(f"  empty link rows: {totals['empty_link_rows']}")
    print(f"  duplicate filenames: {totals['duplicate_filenames']}")
    print(f"  duplicate CSV basenames: {totals['duplicate_csv_basenames']}")
    print(f"  duplicate disk basenames: {totals['duplicate_disk_basenames']}")
    print(f"  duplicate links: {totals['duplicate_links']}")
    print(f"  missing files in disk: {totals['missing_files']}")
    print(f"  extra files on disk: {totals['extra_files']}")
    print(f"  filename case mismatches: {totals['case_mismatches']}")
    print(f"  label/path mismatches: {totals['label_path_mismatches']}")

    examples = (
        ("Malformed CSV rows", report["malformed_rows"]),
        ("Duplicate CSV basenames", report["duplicate_csv_basenames"]),
        ("Duplicate disk basenames", report["duplicate_disk_basenames"]),
        ("Missing files", report["missing_files"]),
        ("Extra files", report["extra_files"]),
        ("Case mismatches", report["case_mismatches"]),
        ("Label/path mismatches", report["label_path_mismatches"]),
    )
    for title, values in examples:
        if not values:
            continue
        print()
        print(f"{title} examples (first {min(show, len(values))}):")
        for value in values[:show]:
            print(f"  {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare data/raw/labels.csv with data/raw/videos."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    parser.add_argument("--show", type=int, default=20, help="Number of examples to print.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 when inconsistencies are found.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args.csv.resolve(), args.videos_dir.resolve())
    print_report(report, max(args.show, 0))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print()
        print(f"Wrote JSON report: {args.output}")

    has_issues = any(
        report["totals"][key] > 0
        for key in (
            "empty_filename_rows",
            "malformed_csv_rows",
            "duplicate_filenames",
            "duplicate_csv_basenames",
            "duplicate_disk_basenames",
            "duplicate_links",
            "missing_files",
            "extra_files",
            "case_mismatches",
            "label_path_mismatches",
        )
    )
    return 1 if args.strict and has_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())

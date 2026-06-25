"""Generate a small balanced metadata CSV for ingestion smoke tests."""

import argparse
import csv
from pathlib import Path

LABELS = ("Safe", "Aggressive", "Sexual", "Superstition")


def generate(output: Path, rows: int = 52) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("link", "category_real", "title", "speech2text"),
        )
        writer.writeheader()
        for index in range(rows):
            label = LABELS[index % len(LABELS)]
            writer.writerow({
                "link": f"mock://training/video-{index:03d}",
                "category_real": label,
                "title": f"Mock {label} video {index:03d}",
                "speech2text": f"Mock transcript for {label} sample number {index}.",
            })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/kidsafe_mock_labels.csv"))
    parser.add_argument("--rows", type=int, default=52)
    args = parser.parse_args()
    generate(args.output, args.rows)
    print(f"Generated {args.rows} rows at {args.output}")

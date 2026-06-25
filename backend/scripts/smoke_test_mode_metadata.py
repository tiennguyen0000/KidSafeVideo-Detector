"""Pure-Python smoke test for 52-row mode-aware distributed metadata."""

import hashlib
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from common.modes import mode_topic, normalize_mode  # noqa: E402

LABELS = ("Safe", "Aggressive", "Sexual", "Superstition")
MODES = ("ultra_light", "balanced")


def main() -> None:
    rows = []
    for index in range(52):
        video_id = f"mock://training/video-{index:03d}"
        shard = int(hashlib.md5(video_id.encode()).hexdigest(), 16) % 4
        rows.append({
            "video_id": video_id,
            "label": LABELS[index % 4],
            "shard": shard,
            "jobs": {(video_id, mode): "pending" for mode in MODES},
        })

    assert len(rows) == 52
    assert {row["label"] for row in rows} == set(LABELS)
    assert {row["shard"] for row in rows} == {0, 1, 2, 3}
    assert len({key for row in rows for key in row["jobs"]}) == 104
    assert mode_topic("video-inference", "balanced") == "video-inference-balanced"
    assert mode_topic("video-training", "ultra_light") == "video-training-ultra-light"
    assert all(normalize_mode(mode) == mode for mode in MODES)
    print("Mode metadata smoke test passed: 52 rows, 104 isolated mode jobs, 4 shards")


if __name__ == "__main__":
    main()

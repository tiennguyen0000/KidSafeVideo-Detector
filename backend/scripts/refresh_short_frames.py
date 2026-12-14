"""
Re-extract frames for samples padded with black frames (videos shorter than 16 s).

Old behaviour: frames were taken at 1 fps, so a 6 s video produced only 6 real
frames and 10 black frames were added at embedding time. This script rebuilds
those samples with 16 real frames, using the same logic as the preprocessing
DAG (common/data/frame_sampling.py): all native frames of the video are
extracted and one random frame is picked per segment.

Kept unchanged: sample_id, split, label, transcript, all samples that already
have 16 frames.

Nothing is deleted without a backup. Before a sample is rewritten:
    samples/<id>/frame_*.jpg          -> <backup>/samples/<id>/frame_*.jpg   (copy)
    embeddings/<mode>/<id>.pt         -> <backup>/embeddings/<mode>/<id>.pt  (move)
    old selected_frames (DB)          -> <backup>/manifest.json + data/reports/
Backup prefix default: backup/padded_frames_v1/  (same MinIO bucket)

Run inside the Airflow container:
    docker compose exec airflow python /opt/airflow/scripts/refresh_short_frames.py                 # dry run
    docker compose exec airflow python /opt/airflow/scripts/refresh_short_frames.py --apply --limit 3
    docker compose exec airflow python /opt/airflow/scripts/refresh_short_frames.py --apply
Then start a new training run from the UI; only the rebuilt samples are re-embedded.
"""

import argparse
import json
import logging
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")

from minio.commonconfig import CopySource  # noqa: E402

from common.io import config, db, storage  # noqa: E402
from common.modes import VALID_MODES  # noqa: E402
from common.data.frame_sampling import (  # noqa: E402
    NUM_FRAME_SEGMENTS,
    extract_frame_pool,
    select_random_frames_per_segment,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
logging.getLogger("common.io.storage").setLevel(logging.WARNING)

LOCAL_CACHE_DIR = "/tmp/embedding_cache"
REPORT_DIR = "/opt/airflow/data/reports"


def find_padded_samples(limit_videos=None):
    rows = db.execute(
        """
        SELECT sample_id, video_id, split, label, selected_frames
        FROM samples
        WHERE selected_frames IS NOT NULL
          AND json_array_length(selected_frames::json) < %s
        ORDER BY video_id, sample_id
        """,
        (NUM_FRAME_SEGMENTS,),
        fetch=True,
    ) or []
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video_id"]].append(r)
    videos = list(by_video.items())
    if limit_videos:
        videos = videos[:limit_videos]
    return videos


def copy_object(src: str, dst: str) -> None:
    storage.client.copy_object(storage.bucket, dst, CopySource(storage.bucket, src))


def backup_sample(sample: dict, backup_prefix: str) -> dict:
    """Copy current frames and move embeddings into the backup prefix (idempotent)."""
    sid = sample["sample_id"]
    marker = f"{backup_prefix}/samples/{sid}/_old_selected_frames.json"
    stats = {"frames": 0, "embeddings": 0, "skipped": False}
    if storage.object_exists(marker):
        # Already backed up by a previous (possibly interrupted) run: never overwrite.
        stats["skipped"] = True
    else:
        for key in storage.list_objects(prefix=f"samples/{sid}/"):
            if key.endswith(".jpg"):
                copy_object(key, f"{backup_prefix}/{key}")
                stats["frames"] += 1
        storage.upload_data(marker, json.dumps({
            "sample_id": sid,
            "video_id": sample["video_id"],
            "selected_frames": sample["selected_frames"],
        }).encode("utf-8"), content_type="application/json")

    for mode in VALID_MODES:
        key = f"embeddings/{mode}/{sid}.pt"
        dst = f"{backup_prefix}/embeddings/{mode}/{sid}.pt"
        local = os.path.join(LOCAL_CACHE_DIR, mode, f"{sid}.pt")
        if storage.object_exists(key):
            if not storage.object_exists(dst):
                copy_object(key, dst)
            storage.delete_object(key)
            stats["embeddings"] += 1
        elif os.path.exists(local) and not storage.object_exists(dst):
            storage.upload_file(dst, local)
            stats["embeddings"] += 1
        if os.path.exists(local):
            os.remove(local)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="Write changes (default: dry run)")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N videos")
    parser.add_argument("--backup-prefix", default="backup/padded_frames_v1")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    width = config.get("data.frame_width", 224)
    height = config.get("data.frame_height", 224)
    videos = find_padded_samples(args.limit)
    n_samples = sum(len(s) for _, s in videos)
    old_dist = Counter(len(json.loads(s["selected_frames"]) if isinstance(s["selected_frames"], str)
                           else s["selected_frames"]) for _, ss in videos for s in ss)
    print(f"Padded samples: {n_samples} in {len(videos)} videos | old real-frame counts: {dict(sorted(old_dist.items()))}")
    print(f"Backup prefix: {args.backup_prefix}/")

    manifest = []
    new_counts = Counter()
    pool_sources = Counter()
    failed = []
    backed_frames = moved_embs = 0

    for vi, (video_id, samples) in enumerate(videos, 1):
        video = db.get_video(video_id)
        if not video or not video.get("storage_path"):
            failed.append((video_id, "no storage_path"))
            continue
        with tempfile.TemporaryDirectory() as tmp:
            local_video = os.path.join(tmp, "video.mp4")
            if not storage.download_file(video["storage_path"], local_video):
                failed.append((video_id, "download failed"))
                continue
            pool, source = extract_frame_pool(local_video, os.path.join(tmp, "frames"), width, height,
                                              NUM_FRAME_SEGMENTS)
            pool_sources[source] += 1
            if len(pool) <= max(len(json.loads(s["selected_frames"]) if isinstance(s["selected_frames"], str)
                                    else s["selected_frames"]) for s in samples):
                failed.append((video_id, f"native pool not larger ({len(pool)} frames)"))
                continue

            for s in samples:
                indices = select_random_frames_per_segment(len(pool), NUM_FRAME_SEGMENTS)
                new_counts[len(indices)] += 1
                entry = {"sample_id": s["sample_id"], "video_id": video_id, "split": s["split"],
                         "label": s["label"], "old_selected_frames": s["selected_frames"],
                         "new_selected_frames": indices, "pool_frames": len(pool), "pool_source": source}
                manifest.append(entry)
                if not args.apply:
                    continue
                b = backup_sample(s, args.backup_prefix)
                backed_frames += b["frames"]
                moved_embs += b["embeddings"]
                for i, idx in enumerate(indices):
                    if not storage.upload_file(f"samples/{s['sample_id']}/frame_{i:02d}.jpg", pool[idx], "image/jpeg"):
                        raise RuntimeError(f"Upload failed for sample {s['sample_id']} frame {i}")
                db.execute(
                    "UPDATE samples SET selected_frames = %s, updated_at = CURRENT_TIMESTAMP "
                    "WHERE sample_id = %s AND video_id = %s",
                    (json.dumps(indices), s["sample_id"], video_id),
                )
        if vi % 50 == 0:
            print(f"  progress: {vi}/{len(videos)} videos")

    print(f"\nFrame pool source per video: {dict(pool_sources)}")
    print(f"New real-frame counts per sample: {dict(sorted(new_counts.items()))}")
    if failed:
        print(f"Skipped videos: {len(failed)} (first 5: {failed[:5]})")

    if not args.apply:
        print("\nDry run only. Re-run with --apply (optionally --limit N) to write changes.")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = json.dumps({"created_at": stamp, "backup_prefix": args.backup_prefix, "samples": manifest},
                         ensure_ascii=False, indent=1).encode("utf-8")
    storage.upload_data(f"{args.backup_prefix}/manifest_{stamp}.json", payload, content_type="application/json")
    os.makedirs(REPORT_DIR, exist_ok=True)
    local_manifest = os.path.join(REPORT_DIR, f"refresh_short_frames_{stamp}.json")
    with open(local_manifest, "wb") as f:
        f.write(payload)

    print(f"\nDone. Samples rebuilt: {len(manifest)} | old frames backed up: {backed_frames} "
          f"| embeddings moved to backup: {moved_embs}")
    print(f"Manifest: {args.backup_prefix}/manifest_{stamp}.json and data/reports/{os.path.basename(local_manifest)}")
    print("Next: start a new training run from the UI (only rebuilt samples are re-embedded).")


if __name__ == "__main__":
    main()

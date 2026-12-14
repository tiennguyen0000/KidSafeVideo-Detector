"""
Extract audio embeddings (PANNs CNN14, frozen) for every video in videos_content.

All audio logic lives in common/data/audio_embedding.py (shared with the
preprocessing DAG, training and inference). This script is the bulk/backfill
entry point: it parallelises download + ffmpeg and skips videos whose embedding
already exists locally or in MinIO (idempotent).

Run inside the Airflow container:
    docker compose exec airflow python /opt/airflow/scripts/extract_audio_embeddings.py --limit 20
    docker compose exec -d airflow sh -c "python /opt/airflow/scripts/extract_audio_embeddings.py \
        > /opt/airflow/data/reports/audio_extract.log 2>&1"
"""

import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")

import numpy as np  # noqa: E402

from common.data import audio_embedding as ae  # noqa: E402
from common.io import db, storage  # noqa: E402


def fetch(video):
    """Download + decode + segment in a worker thread (returns small [16, seg] arrays)."""
    vid, key = video["video_id"], video["storage_path"]
    t0 = time.time()
    data = storage.download_data(key, silent=True)
    if not data:
        return vid, None, False, 0.0, time.time() - t0, "download_failed"
    wav, dur = ae.decode_audio(data)
    del data
    has_audio = ae.has_usable_audio(wav)
    segments = ae.make_segments(wav) if has_audio else None
    return vid, segments, has_audio, dur, time.time() - t0, None


def bounded_map(pool, fn, items, max_pending):
    """Like pool.map but keeps at most max_pending results in flight (bounded RAM)."""
    pending = deque()
    it = iter(items)
    for item in it:
        pending.append(pool.submit(fn, item))
        if len(pending) >= max_pending:
            break
    while pending:
        result = pending.popleft().result()
        nxt = next(it, None)
        if nxt is not None:
            pending.append(pool.submit(fn, nxt))
        yield result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only the first N videos (0 = all)")
    parser.add_argument("--threads", type=int, default=3, help="torch threads for CNN14")
    parser.add_argument("--io-workers", type=int, default=3, help="parallel download/ffmpeg workers")
    args = parser.parse_args()

    os.makedirs(ae.LOCAL_AUDIO_DIR, exist_ok=True)
    videos = db.execute(
        "SELECT video_id, storage_path FROM videos_content WHERE storage_path IS NOT NULL ORDER BY video_id",
        fetch=True,
    ) or []
    if args.limit:
        videos = videos[: args.limit]

    keys = storage.list_objects(prefix=ae.MINIO_AUDIO_PREFIX) or []
    minio_keys = {k if isinstance(k, str) else getattr(k, "object_name", str(k)) for k in keys}

    def already_done(vid):
        if os.path.exists(ae.local_audio_path(vid)):
            return True
        return ae.minio_audio_key(vid) in minio_keys and ae.fetch_cached(vid) is not None

    todo = [v for v in videos if not already_done(v["video_id"])]
    print(f"Videos: {len(videos)} | already done: {len(videos) - len(todo)} | to compute: {len(todo)}", flush=True)
    if not todo:
        return

    model = ae.load_cnn14(args.threads)
    stats = {"no_audio": 0, "failed": 0, "durations": [], "io_s": [], "model_s": []}
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.io_workers) as pool:
        results = bounded_map(pool, fetch, todo, max_pending=args.io_workers * 2)
        for n, (vid, segments, has_audio, dur, io_s, err) in enumerate(results, 1):
            if err:
                stats["failed"] += 1
                print(f"  [{vid}] {err}", flush=True)
                continue
            t0 = time.time()
            out = ae.embed_segments(segments if has_audio else None, model)
            if not has_audio:
                stats["no_audio"] += 1
            stats["model_s"].append(time.time() - t0)
            ae.save_payload({"video_id": vid, **out, "has_audio": bool(has_audio), "duration": float(dur)})

            stats["durations"].append(dur)
            stats["io_s"].append(io_s)
            if n % 25 == 0 or n == len(todo):
                el = time.time() - t_start
                eta = el / n * (len(todo) - n)
                print(f"  progress {n}/{len(todo)} | {el/60:.1f} min elapsed | ETA {eta/60:.1f} min", flush=True)

    d = np.array(stats["durations"]) if stats["durations"] else np.zeros(1)
    summary = {
        "computed": len(stats["durations"]), "no_audio": stats["no_audio"], "failed": stats["failed"],
        "duration_s": {"median": round(float(np.median(d)), 1), "p90": round(float(np.percentile(d, 90)), 1),
                       "max": round(float(d.max()), 1), "over_60s": int((d > ae.MAX_SECONDS).sum())},
        "avg_io_s": round(float(np.mean(stats["io_s"] or [0])), 2),
        "avg_model_s": round(float(np.mean(stats["model_s"] or [0])), 2),
        "wall_min": round((time.time() - t_start) / 60, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

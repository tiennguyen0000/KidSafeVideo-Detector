"""
Refresh transcripts from labels.csv for videos that are already preprocessed.

Use this when only the `speech2text` column of labels.csv changed. Frames,
splits and sample_ids are kept; only the text branch is rebuilt:

    1. Clean the CSV transcript (same TranscriptCleaner as ingestion) and drop
       known Whisper hallucinations that the cleaner does not catch.
    2. For every video whose cleaned transcript differs from the DB:
       - update videos_content.transcript
       - rebuild samples/{sample_id}/transcript.json for all its samples
         (same chunking as preprocessing_dag.extract_transcript)
       - update samples.selected_chunks
       - delete the cached embeddings of those samples (local + MinIO, all modes)
    3. Start a new training run from the UI. Spark only recomputes the deleted
       embeddings; everything else is reused from the cache.

Videos present in the CSV but not in the DB are reported and skipped (they need
the normal ingestion + preprocessing pipeline).

Run inside the Airflow container:
    docker compose exec airflow python /opt/airflow/scripts/refresh_transcripts.py           # dry run
    docker compose exec airflow python /opt/airflow/scripts/refresh_transcripts.py --apply   # write changes
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")

from common.io import db, storage  # noqa: E402
from common.data.transcript_cleaner import clean_transcript  # noqa: E402
from common.modes import VALID_MODES  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
logging.getLogger("common.data.transcript_cleaner").setLevel(logging.ERROR)

# Must match preprocessing_dag.py
NUM_TRANSCRIPT_CHUNKS = 5
WORDS_PER_CHUNK = 50
EMPTY_PLACEHOLDER = "Nội dung rỗng"  # what preprocessing uses when no transcript is available

DEFAULT_CSV = "/opt/airflow/data/raw/labels.csv"
LOCAL_CACHE_DIR = "/tmp/embedding_cache"
MINIO_EMBEDDING_PREFIX = "embeddings"

# Whisper hallucinations on silent/music-only videos that survive TranscriptCleaner.
HALLUCINATION_RE = re.compile(
    r"^\W*(các\s+bạn\s+)?hãy(\s+đăng\s+k[íý](\s+cho)?)?\W*$",
    re.IGNORECASE | re.UNICODE,
)


def normalize_transcript(raw: str) -> Optional[str]:
    """CSV transcript -> value stored in DB (None means 'no transcript')."""
    raw = (raw or "").strip()
    if not raw:
        return None
    cleaned = clean_transcript(raw)
    if not cleaned or HALLUCINATION_RE.match(cleaned):
        return None
    return cleaned


def chunk_transcript(text: str, words_per_chunk: int = WORDS_PER_CHUNK) -> List[str]:
    if not text:
        return []
    words = text.split()
    return [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def select_consecutive_chunks(chunks: List[str], num_chunks: int) -> Tuple[List[str], int]:
    if not chunks:
        return [], 0
    if len(chunks) <= num_chunks:
        return chunks, 0
    start_idx = random.randint(0, len(chunks) - num_chunks)
    return chunks[start_idx:start_idx + num_chunks], start_idx


def build_chunk_payload(video_id: str, title: str, transcript: Optional[str]) -> Tuple[dict, dict]:
    all_chunks = chunk_transcript(transcript or EMPTY_PLACEHOLDER)
    num_content = NUM_TRANSCRIPT_CHUNKS - 1 if title else NUM_TRANSCRIPT_CHUNKS
    selected, start_idx = select_consecutive_chunks(all_chunks, num_content)
    final_chunks = ([title] + selected) if title else selected
    payload = {
        "chunks": final_chunks,
        "start_idx": start_idx,
        "total_chunks": len(all_chunks),
        "video_id": video_id,
        "has_title": bool(title),
    }
    selected_meta = {"start_idx": start_idx, "num_chunks": len(final_chunks), "has_title": bool(title)}
    return payload, selected_meta


def load_csv(path: str) -> Dict[str, str]:
    csv.field_size_limit(10 ** 9)
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            link = (row.get("link") or "").strip()
            if link:
                out[link] = (row.get("speech2text") or row.get("transcript") or "").strip()
    return out


def load_db_state() -> Tuple[Dict[str, dict], Dict[str, List[str]]]:
    videos = {
        r["video_id"]: r
        for r in db.execute(
            """
            SELECT vm.video_id, vc.title, vc.transcript
            FROM videos_meta vm LEFT JOIN videos_content vc ON vc.video_id = vm.video_id
            """,
            fetch=True,
        ) or []
    }
    samples_by_video: Dict[str, List[str]] = defaultdict(list)
    for r in db.execute("SELECT sample_id, video_id FROM samples", fetch=True) or []:
        samples_by_video[r["video_id"]].append(r["sample_id"])
    return videos, samples_by_video


def delete_embeddings(sample_id: str) -> int:
    removed = 0
    for mode in VALID_MODES:
        local = os.path.join(LOCAL_CACHE_DIR, mode, f"{sample_id}.pt")
        if os.path.exists(local):
            os.remove(local)
            removed += 1
        key = f"{MINIO_EMBEDDING_PREFIX}/{mode}/{sample_id}.pt"
        if storage.object_exists(key) and storage.delete_object(key):
            removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--apply", action="store_true", help="Write changes (default: dry run)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for chunk window selection")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    csv_transcripts = load_csv(args.csv)
    videos, samples_by_video = load_db_state()

    stats = Counter()
    changed: List[Tuple[str, Optional[str], Optional[str]]] = []
    not_in_db = []

    for video_id, raw in csv_transcripts.items():
        video = videos.get(video_id)
        if video is None:
            not_in_db.append(video_id)
            continue
        new = normalize_transcript(raw)
        old = (video.get("transcript") or "").strip() or None
        if new == old:
            stats["unchanged"] += 1
            continue
        if old is None:
            stats["empty -> filled"] += 1
        elif new is None:
            stats["filled -> empty (hallucination/blank)"] += 1
        else:
            stats["text changed"] += 1
        changed.append((video_id, old, new))

    affected_samples = sum(len(samples_by_video.get(v, [])) for v, _, _ in changed)
    print(f"CSV videos: {len(csv_transcripts)} | DB videos: {len(videos)}")
    for k, v in stats.most_common():
        print(f"  {k:40s} {v}")
    print(f"Videos to update: {len(changed)} | samples to rebuild: {affected_samples}")
    if not_in_db:
        print(f"Skipped (not in DB, needs ingestion): {len(not_in_db)}")
        for v in not_in_db[:5]:
            print(f"   {v[:100]}")
    for video_id, old, new in changed[:5]:
        print(f"\n  {video_id[:90]}")
        print(f"    old: {(old or '<none>')[:90]!r}")
        print(f"    new: {(new or '<none>')[:90]!r}")

    if not args.apply:
        print("\nDry run only. Re-run with --apply to write changes.")
        return

    rebuilt = 0
    removed_embeddings = 0
    for i, (video_id, _old, new) in enumerate(changed, 1):
        title = (videos[video_id].get("title") or "").strip()
        db.execute(
            """
            INSERT INTO videos_content (video_id, transcript) VALUES (%s, %s)
            ON CONFLICT (video_id) DO UPDATE SET transcript = EXCLUDED.transcript
            """,
            (video_id, new),
        )
        for sample_id in samples_by_video.get(video_id, []):
            payload, meta = build_chunk_payload(video_id, title, new)
            ok = storage.upload_data(
                f"samples/{sample_id}/transcript.json",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                content_type="application/json",
            )
            if not ok:
                raise RuntimeError(f"Failed to upload transcript.json for sample {sample_id}")
            db.execute(
                "UPDATE samples SET selected_chunks = %s, updated_at = CURRENT_TIMESTAMP "
                "WHERE sample_id = %s AND video_id = %s",
                (json.dumps(meta), sample_id, video_id),
            )
            removed_embeddings += delete_embeddings(sample_id)
            rebuilt += 1
        if i % 100 == 0:
            print(f"  progress: {i}/{len(changed)} videos")

    print(f"\nDone. Videos updated: {len(changed)} | samples rebuilt: {rebuilt} "
          f"| embedding files removed: {removed_embeddings}")
    print("Next: start a new training run from the UI (Training page -> Start Training).")


if __name__ == "__main__":
    main()

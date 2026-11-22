"""Download new and backed-up frames of some samples for visual checking.

Usage (inside the airflow container):
    python /opt/airflow/scripts/download_frame_check.py <sample_id> [<sample_id> ...]

Writes to /tmp/frame_check/<sample_id>/new/ and /tmp/frame_check/<sample_id>/old/.
"""
import os
import sys

sys.path.insert(0, "/opt/airflow")
from common.io.storage import StorageClient  # noqa: E402

BACKUP_PREFIX = "backup/padded_frames_v1/"
OUT_DIR = "/tmp/frame_check"


def fetch(storage, prefix, dest):
    os.makedirs(dest, exist_ok=True)
    count = 0
    for key in storage.list_objects(prefix=prefix):
        key = key if isinstance(key, str) else getattr(key, "object_name", str(key))
        if not key.lower().endswith(".jpg"):
            continue
        storage.download_file(key, os.path.join(dest, os.path.basename(key)))
        count += 1
    return count


def main():
    ids = sys.argv[1:]
    if not ids:
        print(__doc__)
        sys.exit(1)
    storage = StorageClient()
    for sid in ids:
        new_n = fetch(storage, f"samples/{sid}/", os.path.join(OUT_DIR, sid, "new"))
        old_n = fetch(storage, f"{BACKUP_PREFIX}samples/{sid}/", os.path.join(OUT_DIR, sid, "old"))
        print(f"{sid}: new={new_n} jpg, old(backup)={old_n} jpg")


if __name__ == "__main__":
    main()

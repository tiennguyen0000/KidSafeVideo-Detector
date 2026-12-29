"""Live PostgreSQL smoke test for durable mode-aware job metadata."""

import sys
import uuid
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from common.io import db  # noqa: E402


def main() -> None:
    marker = uuid.uuid4().hex
    video_id = f"mock://job-store/{marker}"
    job_id = f"train-balanced-{marker}"

    try:
        db.upsert_inference_job(video_id, "ultra_light", f"sample-ul-{marker}")
        db.upsert_inference_job(video_id, "balanced", f"sample-balanced-{marker}")
        ultra_light = db.get_inference_job(video_id, "ultra_light")
        balanced = db.get_inference_job(video_id, "balanced")
        assert ultra_light["sample_id"] != balanced["sample_id"]
        assert ultra_light["mode"] == "ultra_light"
        assert balanced["mode"] == "balanced"
        balanced_recovery = db.get_recoverable_inference_jobs("balanced", limit=100)
        assert any(job["video_id"] == video_id for job in balanced_recovery)
        assert all(job["mode"] == "balanced" for job in balanced_recovery)

        db.create_training_job(
            job_id,
            "balanced",
            "gated",
            {"mode": "balanced", "epochs": 1, "mock_rows": 52},
        )
        db.update_training_job(job_id, "processing")
        db.update_training_job(job_id, "completed", model_id=42)
        training = db.get_training_job(job_id)
        assert training["status"] == "completed"
        assert training["mode"] == "balanced"
        assert training["config"]["mock_rows"] == 52
        assert training["model_id"] == 42
    finally:
        db.execute("DELETE FROM inference_jobs WHERE video_id = %s", (video_id,))
        db.execute("DELETE FROM training_jobs WHERE job_id = %s", (job_id,))

    print("PostgreSQL mode-aware job store smoke test passed")


if __name__ == "__main__":
    main()

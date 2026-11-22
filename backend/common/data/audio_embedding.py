"""
Audio embeddings (PANNs CNN14, frozen) shared by preprocessing, training and inference.

Per video the audio track is decoded with ffmpeg (mono, 32 kHz) and split into
NUM_AUDIO_SEGMENTS segments that cover the whole video (same idea as the 16 frames):
    duration <= MAX_SECONDS : 16 contiguous, equal segments
    duration >  MAX_SECONDS : 16 windows of MAX_SECONDS/16 s, spread evenly
Each segment goes through CNN14 and gives a 2048-d embedding plus 527 AudioSet
tag probabilities (kept for analysis only).

Embeddings are stored per VIDEO (augmented samples of one video share the audio).
The file name is sha1(video_id)[:20] because some video_id values are full URLs:
    local : /tmp/embedding_cache/audio_cnn14/<key>.pt
    MinIO : embeddings_audio/cnn14/<key>.pt
    content: {"video_id": str, "audio_embs": [16, 2048] fp16, "audio_tags": [16, 527] fp16,
              "has_audio": bool, "duration": float}
Videos without an audio track get zeros and has_audio=False.

Requires: ffmpeg, panns_inference, torchlibrosa, librosa (airflow image).
CNN14 weights are kept in a host-mounted directory so they survive container rebuilds.
"""

import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

SAMPLE_RATE = 32000
NUM_AUDIO_SEGMENTS = 16
MAX_SECONDS = 60.0
MIN_SEGMENT_SAMPLES = SAMPLE_RATE  # pad very short segments to 1 s
D_AUDIO = 2048
NUM_TAGS = 527

AUDIO_ENCODER = "cnn14"
LOCAL_AUDIO_DIR = f"/tmp/embedding_cache/audio_{AUDIO_ENCODER}"
MINIO_AUDIO_PREFIX = f"embeddings_audio/{AUDIO_ENCODER}/"
DEFAULT_WEIGHTS_DIR = "/opt/airflow/data/models/panns"
CKPT_NAME = "Cnn14_mAP=0.431.pth"
CKPT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
CKPT_MIN_BYTES = int(3e8)
LABELS_NAME = "class_labels_indices.csv"
LABELS_URL = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"

_MODEL = None
_MODEL_LOCK = threading.Lock()


# ----------------------------------------------------------------------------
# Keys and paths
# ----------------------------------------------------------------------------
def audio_key(video_id) -> str:
    """File-safe cache name for a video (some video_id values are full URLs)."""
    return hashlib.sha1(str(video_id).encode("utf-8")).hexdigest()[:20]


def local_audio_path(video_id, local_dir: str = LOCAL_AUDIO_DIR) -> str:
    return os.path.join(local_dir, f"{audio_key(video_id)}.pt")


def minio_audio_key(video_id) -> str:
    return f"{MINIO_AUDIO_PREFIX}{audio_key(video_id)}.pt"


def weights_dir() -> str:
    return os.environ.get("PANNS_WEIGHTS_DIR", DEFAULT_WEIGHTS_DIR)


# ----------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------
def _download(url: str, path: str, min_bytes: int = 0) -> None:
    if os.path.exists(path) and os.path.getsize(path) > min_bytes:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger.info("Downloading %s -> %s", url, path)
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    if os.path.getsize(tmp) <= min_bytes:
        raise RuntimeError(f"Incomplete download of {url}; place the file manually at {path}")
    os.replace(tmp, path)


def load_cnn14(threads: Optional[int] = None):
    """Load the frozen CNN14 once per process."""
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        wdir = weights_dir()
        labels_src = os.path.join(wdir, LABELS_NAME)
        _download(LABELS_URL, labels_src)
        # panns_inference.config reads the label CSV from ~/panns_data at import time.
        labels_dst = os.path.join(str(Path.home()), "panns_data", LABELS_NAME)
        if not os.path.exists(labels_dst):
            os.makedirs(os.path.dirname(labels_dst), exist_ok=True)
            with open(labels_src, "rb") as src, open(labels_dst, "wb") as dst:
                dst.write(src.read())
        ckpt = os.path.join(wdir, CKPT_NAME)
        _download(CKPT_URL, ckpt, min_bytes=CKPT_MIN_BYTES)

        from panns_inference.models import Cnn14

        if threads:
            torch.set_num_threads(threads)
        model = Cnn14(sample_rate=SAMPLE_RATE, window_size=1024, hop_size=320, mel_bins=64,
                      fmin=50, fmax=14000, classes_num=NUM_TAGS)
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
        model.eval()
        _MODEL = model
        return _MODEL


def decode_audio(mp4_bytes: bytes):
    """Return (waveform float32 mono 32 kHz, duration s). Empty array if no audio."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(mp4_bytes)
        path = f.name
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            capture_output=True, timeout=300,
        )
    finally:
        os.unlink(path)
    wav = np.frombuffer(proc.stdout, dtype=np.float32) if proc.returncode == 0 else np.zeros(0, np.float32)
    return wav, len(wav) / SAMPLE_RATE


def has_usable_audio(wav: np.ndarray) -> bool:
    return len(wav) > SAMPLE_RATE // 10 and float(np.abs(wav).max()) > 1e-4


def make_segments(wav: np.ndarray) -> np.ndarray:
    """Split into NUM_AUDIO_SEGMENTS equal-length segments covering the whole clip."""
    n = len(wav)
    max_n = int(MAX_SECONDS * SAMPLE_RATE)
    if n <= max_n:
        seg = max(1, n // NUM_AUDIO_SEGMENTS)
        starts = [i * seg for i in range(NUM_AUDIO_SEGMENTS)]
    else:
        seg = max_n // NUM_AUDIO_SEGMENTS
        starts = np.linspace(0, n - seg, NUM_AUDIO_SEGMENTS).astype(int).tolist()
    seg_len = max(seg, MIN_SEGMENT_SAMPLES)
    out = np.zeros((NUM_AUDIO_SEGMENTS, seg_len), dtype=np.float32)
    for i, s in enumerate(starts):
        piece = wav[s:s + seg]
        out[i, : len(piece)] = piece
    return out


def embed_segments(segments: Optional[np.ndarray], model=None) -> Dict[str, torch.Tensor]:
    """Run CNN14 on [16, seg] segments. None -> zero embedding (no audio)."""
    if segments is None:
        return {"audio_embs": torch.zeros(NUM_AUDIO_SEGMENTS, D_AUDIO, dtype=torch.float16),
                "audio_tags": torch.zeros(NUM_AUDIO_SEGMENTS, NUM_TAGS, dtype=torch.float16)}
    model = model or load_cnn14()
    with torch.no_grad():
        out = model(torch.from_numpy(segments), None)
    return {"audio_embs": out["embedding"].to(torch.float16),
            "audio_tags": out["clipwise_output"].to(torch.float16)}


def compute_payload(video_id, mp4_bytes: bytes, model=None) -> Dict:
    """Decode + embed one video. Returns the payload stored in the cache."""
    wav, duration = decode_audio(mp4_bytes)
    has_audio = has_usable_audio(wav)
    segments = make_segments(wav) if has_audio else None
    del wav
    out = embed_segments(segments, model)
    return {"video_id": video_id, **out, "has_audio": bool(has_audio), "duration": float(duration)}


# ----------------------------------------------------------------------------
# Cache (local + MinIO)
# ----------------------------------------------------------------------------
def _storage():
    from common.io import storage
    return storage


def save_payload(payload: Dict, local_dir: str = LOCAL_AUDIO_DIR, upload: bool = True) -> str:
    os.makedirs(local_dir, exist_ok=True)
    path = local_audio_path(payload["video_id"], local_dir)
    torch.save(payload, path)
    if upload:
        _storage().upload_file(minio_audio_key(payload["video_id"]), path)
    return path


def fetch_cached(video_id, local_dir: str = LOCAL_AUDIO_DIR) -> Optional[str]:
    """Return local path if the embedding exists locally or in MinIO, else None."""
    path = local_audio_path(video_id, local_dir)
    if os.path.exists(path):
        return path
    data = _storage().download_data(minio_audio_key(video_id), silent=True)
    if not data:
        return None
    os.makedirs(local_dir, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _video_storage_path(video_id) -> Optional[str]:
    from common.io import db
    rows = db.execute("SELECT storage_path FROM videos_content WHERE video_id = %s LIMIT 1",
                      (video_id,), fetch=True)
    return rows[0]["storage_path"] if rows and rows[0].get("storage_path") else None


def ensure_audio_embedding(video_id, storage_path: Optional[str] = None,
                           local_dir: str = LOCAL_AUDIO_DIR, compute_missing: bool = True,
                           mp4_bytes: Optional[bytes] = None) -> Optional[str]:
    """Make sure the audio embedding of a video exists (local + MinIO). Returns local path."""
    path = fetch_cached(video_id, local_dir)
    if path or not compute_missing:
        return path
    if mp4_bytes is None:
        storage_path = storage_path or _video_storage_path(video_id)
        if not storage_path:
            logger.warning("No storage_path for video %s; cannot compute audio embedding", video_id)
            return None
        mp4_bytes = _storage().download_data(storage_path, silent=True)
        if not mp4_bytes:
            logger.warning("Could not download %s for audio embedding", storage_path)
            return None
    payload = compute_payload(video_id, mp4_bytes)
    return save_payload(payload, local_dir)


def sync_audio_embeddings(video_ids: Iterable, local_dir: str = LOCAL_AUDIO_DIR,
                          compute_missing: bool = True, log_every: int = 500) -> Dict[str, int]:
    """Download cached audio embeddings for many videos; compute the missing ones."""
    video_ids = list(dict.fromkeys(video_ids))
    os.makedirs(local_dir, exist_ok=True)
    local = sum(os.path.exists(local_audio_path(v, local_dir)) for v in video_ids)
    downloaded, computed, missing = 0, 0, []
    for i, vid in enumerate(video_ids, 1):
        if os.path.exists(local_audio_path(vid, local_dir)):
            continue
        if fetch_cached(vid, local_dir):
            downloaded += 1
        elif compute_missing and ensure_audio_embedding(vid, local_dir=local_dir):
            computed += 1
        else:
            missing.append(vid)
        if log_every and i % log_every == 0:
            logger.info("  audio sync %s/%s", i, len(video_ids))
    stats = {"videos": len(video_ids), "already_local": local, "downloaded": downloaded,
             "computed": computed, "missing": len(missing)}
    logger.info("Audio embedding sync: %s", stats)
    return stats


def load_audio_tensor(video_id, local_dir: str = LOCAL_AUDIO_DIR) -> Optional[torch.Tensor]:
    """[16, 2048] float32 tensor from the local cache, or None if absent."""
    path = local_audio_path(video_id, local_dir)
    if not os.path.exists(path):
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data["audio_embs"].float()


def get_audio_tensor(video_id, local_dir: str = LOCAL_AUDIO_DIR, compute_missing: bool = True) -> torch.Tensor:
    """Like load_audio_tensor but fetches/computes when missing; zeros as last resort."""
    path = ensure_audio_embedding(video_id, local_dir=local_dir, compute_missing=compute_missing)
    tensor = load_audio_tensor(video_id, local_dir) if path else None
    if tensor is None:
        logger.warning("Audio embedding unavailable for video %s; using zeros", video_id)
        return torch.zeros(NUM_AUDIO_SEGMENTS, D_AUDIO)
    return tensor


__all__: List[str] = [
    "AUDIO_ENCODER", "D_AUDIO", "NUM_AUDIO_SEGMENTS", "LOCAL_AUDIO_DIR", "MINIO_AUDIO_PREFIX",
    "audio_key", "local_audio_path", "minio_audio_key", "load_cnn14", "decode_audio",
    "has_usable_audio", "make_segments", "embed_segments", "compute_payload", "save_payload",
    "fetch_cached", "ensure_audio_embedding", "sync_audio_embeddings", "load_audio_tensor",
    "get_audio_tensor",
]

"""
Frame pool extraction and per-segment frame sampling.

Shared by the preprocessing DAG (new videos) and
backend/scripts/refresh_short_frames.py (fixing existing samples), so training
and inference always use the same frame selection.

Strategy:
    1. Extract frames at 1 fps (original behaviour).
    2. If the video yields fewer than `num_segments` frames (video shorter than
       ~16 s), extract ALL native frames instead, so every sample still gets
       `num_segments` real frames instead of being padded with black images.
    3. Split the pool into `num_segments` equal segments and pick one random
       frame per segment (random => augmented samples of a video differ).
"""

import glob
import os
import random
import subprocess
from typing import List, Tuple

NUM_FRAME_SEGMENTS = 16


def _run_ffmpeg(video_path: str, out_dir: str, vf: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        'ffmpeg', '-y', '-i', video_path,
        '-vf', vf,
        '-vsync', '0',          # keep native frames, no duplication (ffmpeg 4.x)
        '-q:v', '2',
        os.path.join(out_dir, 'frame_%05d.jpg'),
    ]
    subprocess.run(cmd, capture_output=True)
    return sorted(glob.glob(os.path.join(out_dir, 'frame_*.jpg')))


def extract_frame_pool(video_path: str, work_dir: str, width: int = 224, height: int = 224,
                       num_segments: int = NUM_FRAME_SEGMENTS) -> Tuple[List[str], str]:
    """
    Return (sorted frame paths, source) where source is '1fps' or 'native'.

    Videos with at least `num_segments` seconds keep the 1-fps pool. Shorter
    videos fall back to all native frames (e.g. 6 fps YouTube re-encodes,
    25-30 fps TikTok), which normally gives >= num_segments real frames.
    """
    frames = _run_ffmpeg(video_path, os.path.join(work_dir, 'fps1'), f'fps=1,scale={width}:{height}')
    if len(frames) >= num_segments:
        return frames, '1fps'
    native = _run_ffmpeg(video_path, os.path.join(work_dir, 'native'), f'scale={width}:{height}')
    if len(native) > len(frames):
        return native, 'native'
    return frames, '1fps'


def select_random_frames_per_segment(total_frames: int, num_segments: int = NUM_FRAME_SEGMENTS) -> List[int]:
    """Divide the pool into segments and select 1 random frame index per segment."""
    if total_frames <= 0:
        return []
    if total_frames <= num_segments:
        return list(range(total_frames))
    frames_per_segment = total_frames / num_segments
    selected = []
    for i in range(num_segments):
        start = int(i * frames_per_segment)
        end = int((i + 1) * frames_per_segment)
        selected.append(random.randint(start, min(end - 1, total_frames - 1)))
    return selected

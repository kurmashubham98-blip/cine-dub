from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_TARGET_SECONDS = 4.0
_MIN_SECONDS = 2.0
_SILENCE_THRESHOLD = 0.02


def extract_voice_prompt(
    pcm: bytes,
    sample_rate: int = 16000,
) -> Optional[Tuple[bytes, int]]:
    if len(pcm) < int(_MIN_SECONDS * sample_rate) * 2:
        return None

    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    abs_energy = np.abs(arr)
    mask = abs_energy > _SILENCE_THRESHOLD
    if not np.any(mask):
        return None

    indices = np.where(mask)[0]
    start = int(max(0, indices[0] - sample_rate * 0.1))
    end = int(min(len(arr), indices[-1] + sample_rate * 0.1))
    trimmed = arr[start:end]

    total_sec = len(trimmed) / sample_rate
    if total_sec < _MIN_SECONDS:
        return None

    target_frames = int(_TARGET_SECONDS * sample_rate)
    if len(trimmed) <= target_frames:
        raw = (trimmed * 32768.0).astype(np.int16).tobytes()
        return raw, sample_rate

    mid = len(trimmed) // 2
    half = target_frames // 2
    prompt = trimmed[mid - half : mid + half]
    raw = (prompt * 32768.0).astype(np.int16).tobytes()
    return raw, sample_rate

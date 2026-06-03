from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_MAX_STRETCH_RATIO = 1.15
_MIN_STRETCH_RATIO = 0.85


class AudioAligner:
    def fit(
        self,
        audio: bytes,
        target_duration_ms: int,
        sample_rate: int = 24000,
    ) -> bytes:
        pcm = np.frombuffer(audio, dtype=np.float32)
        actual_ms = len(pcm) / sample_rate * 1000
        ratio = actual_ms / target_duration_ms

        if 0.99 <= ratio <= 1.01:
            return audio

        if _MIN_STRETCH_RATIO <= ratio <= _MAX_STRETCH_RATIO:
            try:
                import pyrubberband as pyrb
                stretched = pyrb.time_stretch(pcm, sample_rate, 1.0 / ratio)
                return stretched.astype(np.float32).tobytes()
            except ImportError:
                pass

            try:
                import librosa
                stretched = librosa.effects.time_stretch(
                    y=pcm.astype(np.float32),
                    rate=1.0 / ratio,
                )
                return stretched.astype(np.float32).tobytes()
            except ImportError:
                pass

            return audio

        logger.warning(
            "Duration mismatch too large (%.2fx); returning original", ratio
        )
        return audio

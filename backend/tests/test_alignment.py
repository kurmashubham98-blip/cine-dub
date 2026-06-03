from __future__ import annotations

import numpy as np
import pytest

from app.models.alignment import AudioAligner


class TestAudioAligner:
    def test_passthrough_when_duration_ok(self, sample_audio_24k: bytes):
        aligner = AudioAligner()
        result = aligner.fit(sample_audio_24k, 2000)
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_stretch_via_librosa(self, sample_audio_24k: bytes):
        aligner = AudioAligner()
        result = aligner.fit(sample_audio_24k, 2150)
        pcm = np.frombuffer(result, dtype=np.float32)
        actual_ms = len(pcm) / 24000 * 1000
        assert 1800 <= actual_ms <= 2500

    def test_squash_via_librosa(self, sample_audio_24k: bytes):
        aligner = AudioAligner()
        result = aligner.fit(sample_audio_24k, 1850)
        pcm = np.frombuffer(result, dtype=np.float32)
        actual_ms = len(pcm) / 24000 * 1000
        assert 1600 <= actual_ms <= 2200

    def test_out_of_bounds_returns_original(self, sample_audio_24k: bytes):
        aligner = AudioAligner()
        result = aligner.fit(sample_audio_24k, 4000)
        assert result == sample_audio_24k

    def test_short_audio(self):
        audio = np.zeros(240, dtype=np.float32).tobytes()
        aligner = AudioAligner()
        result = aligner.fit(audio, 100)
        assert isinstance(result, bytes)

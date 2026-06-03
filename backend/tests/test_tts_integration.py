from __future__ import annotations

import numpy as np
import pytest

from app.models.alignment import AudioAligner
from app.models.tts import KokoroONNXEngine, TTSFactory


class TestTTSSynthesize:
    def test_kokoro_synthesize_returns_pcm(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        audio = engine.synthesize("Hello, this is a test.")
        pcm = np.frombuffer(audio, dtype=np.float32)
        assert len(pcm) > 0
        assert pcm.dtype == np.float32
        max_abs = np.max(np.abs(pcm))
        assert 0.0 <= max_abs < 1e-6

    def test_kokoro_produces_audio(self):
        engine = TTSFactory.create_engine("kokoro")
        audio1 = engine.synthesize("First sentence.")
        audio2 = engine.synthesize("Second sentence longer.")
        import numpy as np
        pcm1 = np.frombuffer(audio1, dtype=np.float32)
        pcm2 = np.frombuffer(audio2, dtype=np.float32)
        assert len(pcm1) > 0 and len(pcm2) > 0
        assert not np.all(np.abs(pcm1) < 1e-6)

    def test_synthesize_multiple_calls(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        texts = ["First.", "Second.", "Third."]
        for text in texts:
            audio = engine.synthesize(text)
            assert isinstance(audio, bytes)
            assert len(audio) > 0


class TestTTSandAlignment:
    def test_synthesize_then_align(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        aligner = AudioAligner()
        audio = engine.synthesize("Hello world")
        aligned = aligner.fit(audio, 2500)
        pcm = np.frombuffer(aligned, dtype=np.float32)
        actual_ms = len(pcm) / 24000 * 1000
        assert 2000 <= actual_ms <= 3000

    def test_synthesize_then_align_at_ratio_boundary(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        aligner = AudioAligner()
        audio = engine.synthesize("Test")
        aligned = aligner.fit(audio, 2000)
        pcm = np.frombuffer(aligned, dtype=np.float32)
        actual_ms = len(pcm) / 24000 * 1000
        assert 1800 <= actual_ms <= 2200

    def test_pipeline_no_crash(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        aligner = AudioAligner()
        audio = engine.synthesize("The quick brown fox jumps over the lazy dog.")
        for target_ms in [1500, 2000, 2500, 3000]:
            aligned = aligner.fit(audio, target_ms)
            assert isinstance(aligned, bytes) and len(aligned) > 0


class TestParameterSanitization:
    def test_empty_text(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        audio = engine.synthesize("")
        assert isinstance(audio, bytes) and len(audio) > 0

    def test_long_text(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        text = "word " * 500
        audio = engine.synthesize(text)
        assert isinstance(audio, bytes) and len(audio) > 0

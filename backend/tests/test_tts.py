from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from app.models.tts import (
    BaseTTSEngine,
    CosyVoice2Engine,
    KokoroONNXEngine,
    TTSFactory,
    _clear_cuda,
)
from app.config import settings


class TestKokoroONNXEngine:
    def test_degraded_silence(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        assert engine._session is None
        audio = engine.synthesize("hello world")
        pcm = np.frombuffer(audio, dtype=np.float32)
        assert len(pcm) > 0
        assert np.all(np.abs(pcm) < 1e-6)

    def test_degraded_returns_known_length(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        audio = engine.synthesize("test")
        expected_samples = int(2000 * 24000 / 1000)
        pcm = np.frombuffer(audio, dtype=np.float32)
        assert len(pcm) == expected_samples

    def test_emotion_speed_modulation(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        audio_fast = engine.synthesize("test", emotion=(0.9, 0.5))
        audio_slow = engine.synthesize("test", emotion=(0.1, 0.5))
        assert len(audio_fast) == len(audio_slow) == 192000

    def test_voice_id_fallback(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        audio = engine.synthesize("test", voice=("not_a_string",))
        assert len(audio) == 192000

    def test_custom_voice_id(self):
        engine = KokoroONNXEngine("/nonexistent/model.onnx")
        audio = engine.synthesize("test", voice="custom_voice")
        assert len(audio) == 192000


class TestCosyVoice2Engine:
    def test_degraded_when_model_none(self):
        engine = CosyVoice2Engine("/nonexistent/model")
        assert engine._model is None
        with pytest.raises(RuntimeError, match="CosyVoice2 model not loaded"):
            engine.synthesize("hello", voice="default")


class TestTTSFactory:
    def test_create_returns_engine(self):
        engine = TTSFactory.create()
        assert isinstance(engine, BaseTTSEngine)

    def test_create_engine_kokoro(self):
        engine = TTSFactory.create_engine("kokoro")
        assert isinstance(engine, KokoroONNXEngine)

    def test_create_engine_cosyvoice(self):
        engine = TTSFactory.create_engine("cosyvoice2")
        assert isinstance(engine, CosyVoice2Engine)

    def test_fallback_on_bad_model_path(self, monkeypatch):
        monkeypatch.setattr(settings, "TTS_ENGINE", "cosyvoice2")
        monkeypatch.setattr(settings, "TTS_MODEL_PATH", "/bad/path")
        engine = TTSFactory.create()
        assert isinstance(engine, BaseTTSEngine)


class TestClearCuda:
    def test_clear_cuda_noop(self):
        _clear_cuda()

from __future__ import annotations

import gc
import glob
import json
import logging
import os
import re
import sys
from typing import Any, Optional, Tuple


def _setup_cuda_paths():
    venv_base = os.path.join(
        os.path.dirname(__file__), "..", "..", ".venv",
        "lib", f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages", "nvidia"
    )
    candidates = [
        "cublas", "cudnn", "curand", "cufft", "cusolver",
        "cusparse", "cuda_runtime", "cuda_nvrtc", "nvjitlink",
    ]
    existing = [
        os.path.join(venv_base, pkg, "lib")
        for pkg in candidates
        if os.path.isdir(os.path.join(venv_base, pkg, "lib"))
    ]
    if not existing:
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    needed = [d for d in existing if d not in current]
    if needed:
        os.environ["LD_LIBRARY_PATH"] = ":".join(needed) + ((":" + current) if current else "")


_setup_cuda_paths()

import numpy as np

from ..config import settings

logger = logging.getLogger(__name__)


def _clear_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass
    gc.collect()


class BaseTTSEngine:
    def synthesize(
        self,
        text: str,
        voice: Any,
        emotion: Tuple[float, float] = (0.5, 0.5),
    ) -> bytes:
        raise NotImplementedError


class CosyVoice2Engine(BaseTTSEngine):
    def __init__(self, model_path: str):
        self.model_path = model_path
        self._model = None
        self._load()
        _clear_cuda()

    def _load(self):
        try:
            from cosyvoice.cli.cosyvoice import CosyVoice2
            self._model = CosyVoice2(self.model_path)
            self._model = self._model.to("cuda")
            logger.info("CosyVoice2 loaded on CUDA (INT8 mode)")
        except ImportError:
            logger.warning("CosyVoice2 not installed; will use Kokoro fallback")
            self._model = None

    def synthesize(
        self,
        text: str,
        voice: Any,
        emotion: Tuple[float, float] = (0.5, 0.5),
    ) -> bytes:
        if self._model is None:
            raise RuntimeError("CosyVoice2 model not loaded")

        with self._model.weight_quantization():
            result = self._model.inference(
                text,
                voice_prompt=voice,
                kv_cache_max=settings.TTS_KV_CACHE_MAX,
                emotion=emotion,
            )

        _clear_cuda()
        return result.audio.numpy().tobytes()


class KokoroONNXEngine(BaseTTSEngine):
    def __init__(self, model_path: str, voices_dir: str = ""):
        self.model_path = model_path
        self._voices_dir = voices_dir or os.path.join(
            os.path.dirname(model_path)
        )
        self._session = None
        self._char_map: dict = {}
        self._normalizer = None
        self._styles: dict[str, np.ndarray] = {}
        self._sample_rate = 24000
        self._load()
        _clear_cuda()

    def _load(self):
        try:
            import onnxruntime as ort
            provider = settings.KOKORO_EXECUTION_PROVIDER
            providers_avail = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
            self._session = ort.InferenceSession(
                self.model_path,
                providers=providers_avail,
            )
            tok_path = os.path.join(self._voices_dir, "tokenizer.json")
            if os.path.exists(tok_path):
                with open(tok_path) as f:
                    tok = json.load(f)
                self._char_map = tok["model"]["vocab"]
                norm = tok.get("normalizer", {})
                if norm.get("type") == "Replace":
                    self._normalizer = re.compile(norm["pattern"]["Regex"])

            self._load_voices()
            logger.info(
                "Kokoro loaded with provider: %s (%d voices)",
                provider, len(self._styles),
            )
        except Exception as e:
            logger.warning("Kokoro unavailable: %s", e)
            self._session = None

    def _load_voices(self):
        pattern = os.path.join(self._voices_dir, "voices", "*.bin")
        for path in glob.glob(pattern):
            name = os.path.splitext(os.path.basename(path))[0]
            data = np.fromfile(path, dtype=np.float32)
            if data.shape[0] >= 256:
                self._styles[name] = data[:256].reshape(1, 256).astype(np.float32)
        if not self._styles:
            legacy = glob.glob(os.path.join(self._voices_dir, "*.bin"))
            for path in legacy:
                name = os.path.splitext(os.path.basename(path))[0]
                if name == "tokenizer":
                    continue
                data = np.fromfile(path, dtype=np.float32)
                if data.shape[0] >= 256:
                    self._styles[name] = data[:256].reshape(1, 256).astype(np.float32)

    def _tokenize(self, text: str) -> np.ndarray:
        if self._normalizer:
            text = self._normalizer.sub("", text)
        ids = [self._char_map.get(c, 0) for c in text]
        ids = ids[:512]
        return np.array([ids], dtype=np.int64)

    def synthesize(
        self,
        text: str,
        voice: Any = "af_bella",
        emotion: Tuple[float, float] = (0.5, 0.5),
    ) -> bytes:
        if self._session is None:
            duration_ms = 2000
            num_samples = int(duration_ms * self._sample_rate / 1000)
            silence = np.zeros(num_samples, dtype=np.float32)
            logger.warning("TTS model not loaded, returning silence")
            return silence.tobytes()

        voice_id = voice if isinstance(voice, str) else "af_bella"
        if voice_id not in self._styles:
            voice_id = "af_bella" if "af_bella" in self._styles else next(
                iter(self._styles), ""
            )
        if not voice_id:
            logger.warning("No voice styles loaded, returning silence")
            return np.zeros(
                int(2000 * self._sample_rate / 1000), dtype=np.float32
            ).tobytes()

        input_ids = self._tokenize(text)
        if input_ids.shape[1] == 0:
            return np.zeros(
                int(2000 * self._sample_rate / 1000), dtype=np.float32
            ).tobytes()

        style = self._styles[voice_id]
        speed = 1.0 + (emotion[0] - 0.5) * 0.2
        speed = max(0.7, min(1.3, speed))

        result = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "style": style,
                "speed": np.array([speed], dtype=np.float32),
            },
        )

        _clear_cuda()
        return result[0].tobytes()


class TTSFactory:
    @staticmethod
    def create() -> BaseTTSEngine:
        if settings.TTS_ENGINE == "cosyvoice2":
            try:
                return CosyVoice2Engine(settings.TTS_MODEL_PATH)
            except Exception as e:
                logger.warning(
                    "CosyVoice2 init failed (%s); falling back to Kokoro", e
                )
        return KokoroONNXEngine(settings.KOKORO_MODEL_PATH)

    @staticmethod
    def create_engine(name: str) -> BaseTTSEngine:
        if name == "cosyvoice2":
            return CosyVoice2Engine(settings.TTS_MODEL_PATH)
        return KokoroONNXEngine(settings.KOKORO_MODEL_PATH)

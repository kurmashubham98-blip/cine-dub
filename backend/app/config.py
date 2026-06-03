import os
import logging
from dataclasses import dataclass, field
from typing import Tuple

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _detect_gpu() -> dict:
    try:
        import pynvml
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        if count > 0:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name_raw = pynvml.nvmlDeviceGetName(handle)
            name = name_raw.decode() if isinstance(name_raw, bytes) else name_raw
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_gb = round(info.total / 1e9, 2)
            logger.info("GPU detected: %s (%s GB VRAM)", name, vram_gb)
            return {"device": "cuda", "name": name, "vram_gb": vram_gb}
        logger.info("No NVIDIA GPU found")
    except ImportError:
        logger.info("pynvml not installed, trying torch")
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                total = torch.cuda.get_device_properties(0).total_memory
                vram_gb = round(total / 1e9, 2)
                logger.info("GPU detected via torch: %s (%s GB VRAM)", name, vram_gb)
                return {"device": "cuda", "name": name, "vram_gb": vram_gb}
        except Exception:
            pass
        logger.info("CUDA not available, using CPU")
    except Exception as e:
        logger.warning("GPU detection error: %s", e)
    return {"device": "cpu", "name": "", "vram_gb": 0.0}


def _select_tts_engine(gpu: dict) -> Tuple[str, str]:
    engine = os.getenv("CINE_TTS_ENGINE", "")
    if engine:
        ep = "CUDAExecutionProvider" if gpu["device"] == "cuda" else "CPUExecutionProvider"
        return engine, ep
    if gpu["device"] == "cuda":
        return "kokoro", "CUDAExecutionProvider"
    return "kokoro", "CPUExecutionProvider"


@dataclass
class Settings:
    DEVICE: str = "cpu"
    GPU_NAME: str = ""
    VRAM_GB: float = 0.0

    TTS_ENGINE: str = "kokoro"
    TTS_MODEL_PATH: str = "./models/CosyVoice2-0.5B"
    TTS_PRECISION: str = "int8"
    TTS_KV_CACHE_MAX: int = 2048
    KOKORO_MODEL_PATH: str = "./models/kokoro/kokoro-v1.0.onnx"
    KOKORO_EXECUTION_PROVIDER: str = "CPUExecutionProvider"

    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""

    STT_MODEL: str = "whisper-large-v3-turbo"
    STT_MIN_SILENCE_MS: int = 500
    STT_MAX_REQUESTS_DAILY: int = 2000

    TRANSLATION_SRC_LANG: str = "auto"
    TRANSLATION_TGT_LANG: str = "en"
    TRANSLATION_MODEL: str = "meta-llama/llama-3.1-8b-instant"
    TRANSLATION_FALLBACK_MODEL: str = "openrouter/free"
    TRANSLATION_RPM: int = 30
    TRANSLATION_TIMEOUT_SEC: float = 2.0

    VOICE_PROFILE_CACHE_SIZE: int = 16

    HOST: str = "0.0.0.0"
    PORT: int = 8765
    WS_MAX_QUEUE: int = 100
    LOG_LEVEL: str = "info"

    @classmethod
    def load(cls) -> "Settings":
        gpu = _detect_gpu()
        engine, provider = _select_tts_engine(gpu)

        if engine == "cosyvoice2" and gpu["device"] != "cuda":
            logger.warning(
                "CosyVoice2 selected but no GPU detected; falling back to Kokoro"
            )
            engine = "kokoro"
            provider = "CPUExecutionProvider"

        return cls(
            DEVICE=gpu["device"],
            GPU_NAME=gpu["name"],
            VRAM_GB=gpu["vram_gb"],
            TTS_ENGINE=engine,
            TTS_MODEL_PATH=os.getenv(
                "CINE_TTS_MODEL_PATH", "./models/CosyVoice2-0.5B"
            ),
            TTS_PRECISION=os.getenv("CINE_TTS_PRECISION", "int8"),
            TTS_KV_CACHE_MAX=int(os.getenv("CINE_KV_CACHE_MAX", "2048")),
            KOKORO_MODEL_PATH=os.getenv(
                "CINE_KOKORO_MODEL_PATH", "./models/kokoro/kokoro-v1.0.onnx"
            ),
            KOKORO_EXECUTION_PROVIDER=os.getenv(
                "CINE_KOKORO_PROVIDER", provider
            ),
            GROQ_API_KEY=os.getenv("GROQ_API_KEY", ""),
            OPENROUTER_API_KEY=os.getenv("OPENROUTER_API_KEY", ""),
            STT_MODEL=os.getenv("CINE_STT_MODEL", "whisper-large-v3-turbo"),
            STT_MIN_SILENCE_MS=int(
                os.getenv("CINE_STT_MIN_SILENCE_MS", "500")
            ),
            STT_MAX_REQUESTS_DAILY=int(
                os.getenv("CINE_STT_MAX_REQUESTS_DAILY", "2000")
            ),
            TRANSLATION_SRC_LANG=os.getenv(
                "CINE_SRC_LANG", "auto"
            ),
            TRANSLATION_TGT_LANG=os.getenv(
                "CINE_TGT_LANG", "en"
            ),
            TRANSLATION_MODEL=os.getenv(
                "CINE_TRANSLATION_MODEL", "meta-llama/llama-3.1-8b-instant"
            ),
            TRANSLATION_FALLBACK_MODEL=os.getenv(
                "CINE_TRANSLATION_FALLBACK_MODEL", "openrouter/free"
            ),
            TRANSLATION_RPM=int(os.getenv("CINE_TRANSLATION_RPM", "30")),
            TRANSLATION_TIMEOUT_SEC=float(
                os.getenv("CINE_TRANSLATION_TIMEOUT_SEC", "2.0")
            ),
            VOICE_PROFILE_CACHE_SIZE=int(
                os.getenv("CINE_VOICE_PROFILE_CACHE_SIZE", "16")
            ),
            HOST=os.getenv("CINE_HOST", "0.0.0.0"),
            PORT=int(os.getenv("CINE_PORT", "8765")),
            WS_MAX_QUEUE=int(os.getenv("CINE_WS_MAX_QUEUE", "100")),
            LOG_LEVEL=os.getenv("CINE_LOG_LEVEL", "info"),
        )


settings = Settings.load()

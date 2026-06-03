from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class VoiceProfile:
    def __init__(
        self,
        voice_id: str,
        features: Optional[np.ndarray],
        audio_prompt: Optional[bytes] = None,
        sample_rate: int = 16000,
    ):
        self.voice_id = voice_id
        self.features = features
        self.audio_prompt = audio_prompt
        self.sample_rate = sample_rate


class VoiceProfileManager:
    def __init__(self, max_size: int = 16):
        self._max_size = max_size
        self._profiles: OrderedDict[str, VoiceProfile] = OrderedDict()

    def get_or_create(
        self,
        session_id: str,
        speaker: str,
        audio_sample: Optional[bytes] = None,
        sample_rate: int = 16000,
    ) -> VoiceProfile:
        key = f"{session_id}:{speaker}"

        if key in self._profiles:
            self._profiles.move_to_end(key)
            return self._profiles[key]

        profile = self._build_profile(audio_sample, sample_rate)
        self._profiles[key] = profile
        self._profiles.move_to_end(key)

        if len(self._profiles) > self._max_size:
            evicted = self._profiles.popitem(last=False)
            logger.debug("Evicted voice profile: %s", evicted[0])

        logger.info(
            "Voice profile %s (cache size: %d)", key, len(self._profiles)
        )
        return profile

    def find_matching_speaker(
        self,
        session_id: str,
        audio_sample: bytes,
        threshold: float = 3.0,
    ) -> Optional[str]:
        query = self._extract_features(audio_sample)
        if query is None:
            return None

        best_id = None
        best_dist = float("inf")

        for key, profile in self._profiles.items():
            if not key.startswith(f"{session_id}:"):
                continue
            if profile.features is None:
                continue
            dist = self._feature_distance(query, profile.features)
            if dist < best_dist:
                best_dist = dist
                best_id = profile.voice_id

        if best_dist < threshold:
            return best_id
        return None

    def rebuild_from_audio(
        self,
        session_id: str,
        speaker: str,
        audio_sample: bytes,
        sample_rate: int = 16000,
    ) -> VoiceProfile:
        key = f"{session_id}:{speaker}"
        profile = self._build_profile(audio_sample, sample_rate)
        self._profiles[key] = profile
        self._profiles.move_to_end(key)
        logger.info("Rebuilt profile %s from fresh audio", key)
        return profile

    def _build_profile(
        self,
        audio_sample: Optional[bytes],
        sample_rate: int = 16000,
    ) -> VoiceProfile:
        if audio_sample is None:
            return VoiceProfile(
                voice_id="default", features=None, audio_prompt=None
            )

        features = self._extract_features(audio_sample)
        voice_id = f"v{abs(hash(audio_sample[:1000])) % 10000:04d}"
        return VoiceProfile(
            voice_id=voice_id,
            features=features,
            audio_prompt=audio_sample,
            sample_rate=sample_rate,
        )

    def _extract_features(
        self, audio_sample: bytes
    ) -> Optional[np.ndarray]:
        if len(audio_sample) < 320:
            return None
        try:
            arr = (
                np.frombuffer(audio_sample, dtype=np.int16).astype(np.float32)
                / 32768.0
            )
            frame_size = 512
            hop = 256
            energy_bands = []
            for i in range(0, len(arr) - frame_size, hop):
                frame = arr[i : i + frame_size]
                spec = np.abs(np.fft.rfft(frame))
                bands = np.array_split(spec, 8)
                band_energies = [np.sum(b) for b in bands]
                energy_bands.append(band_energies)
            if not energy_bands:
                return None
            return np.mean(energy_bands, axis=0)
        except Exception as e:
            logger.debug("Feature extraction error: %s", e)
            return None

    def _feature_distance(
        self, a: np.ndarray, b: np.ndarray
    ) -> float:
        if len(a) != len(b):
            return float("inf")
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        return float(np.linalg.norm(a_norm - b_norm))

    def remove(self, session_id: str, speaker: str):
        key = f"{session_id}:{speaker}"
        self._profiles.pop(key, None)

    def clear_session(self, session_id: str):
        to_remove = [k for k in self._profiles if k.startswith(f"{session_id}:")]
        for k in to_remove:
            self._profiles.pop(k, None)

    def __len__(self) -> int:
        return len(self._profiles)

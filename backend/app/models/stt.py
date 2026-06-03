from __future__ import annotations

import asyncio
import logging
import struct
import time
from typing import Optional

import numpy as np

from ..config import settings
from .diarization import SpeakerSegment

logger = logging.getLogger(__name__)

_DAILY_LIMIT = settings.STT_MAX_REQUESTS_DAILY
_HEADER_REMAINING_REQUESTS = "x-ratelimit-remaining-requests"
_HEADER_REMAINING_TOKENS = "x-ratelimit-remaining-tokens"
_MAX_RETRIES = 3
_RETRY_BACKOFF = [1.0, 2.0, 4.0]


def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(pcm)
    header_size = 44
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        header_size + data_size - 8,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + pcm


class VADAccumulator:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._pcm_buffer = bytearray()
        self._silence_samples = 0
        self._speech_active = False
        self._segment_start_time = 0.0
        self._segment_peak_energy = 0.0
        self._last_chunk_time = 0.0
        self._total_samples = 0
        self._vad_model = None

        frame_ms = 30
        self._frame_samples = int(sample_rate * frame_ms / 1000)
        self._min_silence_samples = int(
            settings.STT_MIN_SILENCE_MS * sample_rate / 1000
        )

    def _load_vad(self):
        if self._vad_model is not None:
            return True
        try:
            import torch
            import silero_vad
            self._vad_model = silero_vad.load_silero_vad()
            return True
        except ImportError:
            logger.debug("silero-vad not available, using energy VAD")
            return False

    async def feed(
        self, pcm: bytes, sample_rate: int, video_time: float
    ) -> Optional[SpeakerSegment]:
        self._last_chunk_time = video_time
        sample_bytes = 2

        is_speech = await asyncio.to_thread(
            self._detect_speech, pcm, sample_rate
        )

        self._pcm_buffer.extend(pcm)
        self._total_samples += len(pcm) // sample_bytes

        if not self._speech_active and is_speech:
            self._speech_active = True
            self._silence_samples = 0
            self._segment_start_time = video_time
            self._segment_peak_energy = 0.0
            logger.info("Session: Speech started at t=%.2fs", video_time)

        if self._speech_active:
            chunk_energy = self._compute_energy(pcm)
            if chunk_energy > self._segment_peak_energy:
                self._segment_peak_energy = chunk_energy

            if is_speech:
                self._silence_samples = 0
            else:
                self._silence_samples += len(pcm) // sample_bytes

            if (
                self._silence_samples > self._min_silence_samples
                and self._speech_active
            ):
                segment = self._flush(video_time)
                if segment:
                    return segment

        return None

    def _detect_speech(self, pcm: bytes, sample_rate: int) -> bool:
        frame_samples = self._frame_samples
        if len(pcm) < frame_samples * 2:
            frame_samples = len(pcm) // 2
            if frame_samples < 80:
                if len(pcm) < 2:
                    return False
                total = sum(pcm[i] for i in range(0, len(pcm), 2))
                energy = abs(total) / (len(pcm) // 2)
                return energy > 15

        if self._load_vad():
            try:
                import torch
                audio_f32 = (
                    np.frombuffer(pcm[: frame_samples * 2], dtype=np.int16)
                    .astype(np.float32) / 32768.0
                )
                tensor = torch.from_numpy(audio_f32)
                prob = self._vad_model(tensor, sample_rate).item()
                if prob > 0.2: # Log lower than threshold to see potential detections
                    logger.debug("VAD prob: %.3f (active: %s)", prob, self._speech_active)
                return prob > 0.4
            except Exception as e:
                logger.debug("silero-vad inference error: %s", e)

        samples = len(pcm) // 2
        if samples == 0:
            return False
        arr = np.frombuffer(pcm[: samples * 2], dtype=np.int16)
        energy = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
        threshold = max(15.0, float(np.percentile(np.abs(arr), 80) * 0.3))
        is_speech = energy > threshold
        if energy > 5: # Log some energy activity
             logger.debug("Energy VAD: energy=%.2f threshold=%.2f speech=%s", energy, threshold, is_speech)
        return is_speech

    def _flush(self, video_time: float) -> Optional[SpeakerSegment]:
        if not self._pcm_buffer:
            return None

        pcm_bytes = bytes(self._pcm_buffer)
        duration_ms = int(len(pcm_bytes) / 2 / self.sample_rate * 1000)
        if duration_ms < 100:
            self._reset_state()
            return None

        energy = self._compute_energy(pcm_bytes)
        pitch_var = self._compute_pitch_variance(pcm_bytes)

        segment = SpeakerSegment(
            speaker_id="",
            start_time=self._segment_start_time,
            end_time=video_time,
            duration_ms=duration_ms,
            opus_data=pcm_bytes,
            raw_audio_sample=pcm_bytes,
            wav_data=pcm_to_wav(pcm_bytes, self.sample_rate),
            energy=energy,
            peak_energy=self._segment_peak_energy,
            pitch_variance=pitch_var,
            video_time=video_time,
        )

        logger.debug(
            "Segment flushed: %.2fs-%.2fs (%dms, e=%.3f, peak=%.3f, pv=%.3f)",
            self._segment_start_time,
            video_time,
            duration_ms,
            energy,
            self._segment_peak_energy,
            pitch_var,
        )

        self._reset_state()
        return segment

    def _reset_state(self):
        self._pcm_buffer.clear()
        self._speech_active = False
        self._silence_samples = 0
        self._segment_start_time = 0.0
        self._segment_peak_energy = 0.0

    def _compute_energy(self, pcm: bytes) -> float:
        if len(pcm) < 2:
            return 0.0
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(arr ** 2)) / 32768.0)

    def _compute_pitch_variance(self, pcm: bytes) -> float:
        if len(pcm) < 256:
            return 0.0
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        fft = np.fft.rfft(arr[: min(len(arr), 4096)])
        mag = np.abs(fft)
        if np.sum(mag) < 1e-6:
            return 0.0
        centroid = np.sum(mag * np.arange(len(mag))) / np.sum(mag)
        variance = np.sum(mag * ((np.arange(len(mag)) - centroid) ** 2)) / np.sum(mag)
        return float(variance / len(mag))

    def reset(self):
        self._reset_state()
        self._total_samples = 0

    @property
    def buffered_ms(self) -> int:
        return int(len(self._pcm_buffer) / 2 / self.sample_rate * 1000)


class GroqSTTClient:
    def __init__(self):
        import httpx
        self._client = httpx.AsyncClient(
            base_url="https://api.groq.com",
            timeout=30.0,
        )
        self._headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        }
        self._remaining_requests = _DAILY_LIMIT
        self._remaining_tokens = 1000000

    async def transcribe(
        self, audio_data: bytes, timeout: float = 5.0,
        language: Optional[str] = None,
    ) -> Optional[str]:
        if not settings.GROQ_API_KEY:
            logger.warning("GROQ_API_KEY not set — STT unavailable")
            return None
        if self._remaining_requests <= 0:
            logger.warning("Daily STT request limit reached (%d)", _DAILY_LIMIT)
            return None

        wav_data = pcm_to_wav(audio_data, 16000) if not audio_data.startswith(b"RIFF") else audio_data

        import httpx
        for attempt in range(_MAX_RETRIES):
            try:
                resp = await asyncio.wait_for(
                    self._client.post(
                        "/openai/v1/audio/transcriptions",
                        headers=self._headers,
                        files={
                            "file": ("audio.wav", wav_data, "audio/wav"),
                        },
                        data={
                            "model": settings.STT_MODEL,
                            "response_format": "json",
                        },
                    ),
                    timeout=timeout,
                )
                resp.raise_for_status()
                self._parse_rate_limits(resp.headers)
                data = resp.json()
                text = data.get("text", "").strip()
                if text:
                    logger.debug("STT (%dms): %r", len(wav_data), text[:100])
                    return text
                return ""

            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status == 429:
                    remaining = int(e.response.headers.get(
                        _HEADER_REMAINING_REQUESTS, 0
                    ))
                    self._remaining_requests = remaining
                    if attempt < _MAX_RETRIES - 1 and remaining <= 0:
                        wait = _RETRY_BACKOFF[attempt]
                        logger.warning(
                            "Groq STT rate limited, retry in %.1fs", wait
                        )
                        await asyncio.sleep(wait)
                        continue
                    logger.warning("Groq STT rate limit exhausted")
                    return None
                elif status == 413:
                    logger.warning("Groq STT payload too large (%d bytes)", len(wav_data))
                    return None
                elif status >= 500:
                    if attempt < _MAX_RETRIES - 1:
                        await asyncio.sleep(_RETRY_BACKOFF[attempt])
                        continue
                    logger.error("Groq STT server error: %d", status)
                    return None
                else:
                    logger.error("Groq STT error %d: %s", status, e.response.text[:200])
                    return None

            except asyncio.TimeoutError:
                if attempt < _MAX_RETRIES - 1:
                    logger.debug("Groq STT timeout (%.1fs), retry", timeout)
                    continue
                logger.debug("Groq STT timed out after %d retries", _MAX_RETRIES)
                return None

            except Exception as e:
                logger.error("Groq STT error: %s", e)
                return None

        return None

    def _parse_rate_limits(self, headers):
        try:
            r = headers.get(_HEADER_REMAINING_REQUESTS)
            if r is not None:
                self._remaining_requests = int(r)
            t = headers.get(_HEADER_REMAINING_TOKENS)
            if t is not None:
                self._remaining_tokens = int(t)
        except (ValueError, TypeError):
            pass

    async def close(self):
        await self._client.aclose()

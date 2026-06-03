from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

import numpy as np

from ..config import settings
from ..models.stt import GroqSTTClient, VADAccumulator
from ..models.translation import TranslationEngine
from ..models.tts import TTSFactory
from ..models.alignment import AudioAligner
from ..models.diarization import DiarizationEngine, SpeakerSegment
from ..subtitle.service import SubtitleService
from ..voice_profiles.manager import VoiceProfileManager
from ..websocket.protocol import (
    CineDubMessage,
    DubChunkMessage,
    FlushMessage,
    SpeakerUpdateMessage,
)

logger = logging.getLogger(__name__)

_SKIP_DEADLINE_SEC = 0.3
_MAX_SEGMENT_BUDGET_SEC = 3.0
_QUEUE_DRAIN_BATCH = 20


class SessionState(Any):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    DISCONNECTED = "disconnected"


class DubbingOrchestrator:
    def __init__(
        self,
        session_id: str,
        send_callback: Callable[[CineDubMessage], Awaitable[None]],
    ):
        self.session_id = session_id
        self._send = send_callback

        self.vad = VADAccumulator(sample_rate=16000)
        self.diarizer = DiarizationEngine(threshold=2.5)
        self.stt = GroqSTTClient()
        self.translator = TranslationEngine()
        self.tts = TTSFactory.create()
        self.aligner = AudioAligner()
        self.profiles = VoiceProfileManager(
            max_size=settings.VOICE_PROFILE_CACHE_SIZE
        )
        self.subtitles = SubtitleService()

        self._state = SessionState.CONNECTING
        self._video_time: float = 0.0
        self._paused: bool = False
        self._playback_rate: float = 1.0
        self._voice_mode: str = "fidelity"

        self._pending_segments: asyncio.Queue = asyncio.Queue(
            maxsize=settings.WS_MAX_QUEUE
        )
        self._processor_task: Optional[asyncio.Task] = None
        self._stats_task: Optional[asyncio.Task] = None
        self._segment_metrics: Dict[str, Any] = {
            "processed": 0, "skipped_deadline": 0, "skipped_overflow": 0,
            "stt_failed": 0, "translation_failed": 0, "tts_fallback": 0,
            "total_latency_ms": 0.0,
        }
        self._running = True

    @property
    def state(self) -> str:
        return self._state

    async def start(self):
        self._state = SessionState.CONNECTED
        self._processor_task = asyncio.create_task(self._process_loop())
        self._stats_task = asyncio.create_task(self._stats_loop())
        self.translator.set_languages(
            src=settings.TRANSLATION_SRC_LANG,
            tgt=settings.TRANSLATION_TGT_LANG,
        )
        logger.info("Orchestrator %s started", self.session_id)

    async def shutdown(self):
        self._state = SessionState.DISCONNECTED
        self._running = False
        for task in [self._processor_task, self._stats_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        await self.stt.close()
        await self.translator.close()
        self.profiles.clear_session(self.session_id)
        m = self._segment_metrics
        self.subtitles.clear()
        logger.info(
            "Orchestrator %s shut down — processed=%d skipped=%d "
            "stt_fail=%d trans_fail=%d tts_fallback=%d",
            self.session_id, m["processed"], m["skipped_deadline"],
            m["stt_failed"], m["translation_failed"], m["tts_fallback"],
        )

    def mark_reconnecting(self):
        self._state = SessionState.RECONNECTING

    def mark_connected(self):
        self._state = SessionState.CONNECTED

    async def on_audio_chunk(
        self, pcm: bytes, video_time: float, sample_rate: int
    ):
        self._video_time = video_time
        if self._paused:
            return

        # Log once in a while to confirm chunks are arriving
        if self._segment_metrics["processed"] % 100 == 0:
            logger.info("Session %s: Receiving audio chunks (vt=%.2f, pcm=%d)", 
                        self.session_id, video_time, len(pcm))

        segment = await self.vad.feed(pcm, sample_rate, video_time)
        if segment is not None:
            logger.info("Session %s: Segment detected (%.2fs - %.2fs, %dms)",
                        self.session_id, segment.start_time, segment.end_time, segment.duration_ms)
            self._enqueue_or_drop(segment)

    async def on_seek(self, video_time: float):
        logger.info("Seek to %.2f", video_time)
        self._video_time = video_time
        self._drain_all()
        await self._send_flush()
        replayed = self.subtitles.get_cues_for_time(video_time)
        if replayed:
            await self.on_subtitle_payload(replayed)

    async def on_reconnect(self, video_time: float):
        logger.info("Reconnect at %.2f", video_time)
        self._video_time = video_time
        self._drain_all()
        self.vad.reset()
        self._state = SessionState.CONNECTED
        self.profiles.clear_session(self.session_id)
        await self._send_flush()
        replayed = self.subtitles.get_cues_for_time(video_time)
        if replayed:
            await self.on_subtitle_payload(replayed)

    async def on_pause(self):
        self._paused = True
        logger.debug("Paused at %.2f", self._video_time)

    async def on_resume(self, video_time: float):
        self._paused = False
        self._video_time = video_time
        logger.debug("Resumed at %.2f", video_time)

    async def on_speed_change(self, rate: float):
        self._playback_rate = rate
        logger.debug("Speed -> %.2f", rate)

    async def on_subtitle_payload(self, data_or_cues: Any):
        if isinstance(data_or_cues, dict):
            cues = self.subtitles.ingest(data_or_cues)
        elif isinstance(data_or_cues, list):
            cues = self.subtitles.ingest({"cues": data_or_cues})
        else:
            return

        if not cues:
            return

        skipped = 0
        queued = 0
        for cue in cues:
            start = cue.get("start", 0) / 1000.0
            end = cue.get("end", 0) / 1000.0
            if start == 0 and end == 0 and cue.get("text"):
                logger.debug("Skipping overlay text (no timestamp): %r", cue["text"][:60])
                continue
            if end < self._video_time - _SKIP_DEADLINE_SEC:
                skipped += 1
                continue

            segment = SpeakerSegment(
                speaker_id="",
                start_time=start,
                end_time=end,
                duration_ms=int((end - start) * 1000),
                opus_data=b"",
                transcript=cue.get("text", ""),
            )
            speaker_id = self.diarizer.assign_speaker(segment)
            segment.speaker_id = speaker_id
            self._enqueue_or_drop(segment)
            queued += 1

        if skipped:
            logger.debug(
                "Subtitle: skipped %d past cues, queued %d", skipped, queued
            )

    async def on_config_update(self, config: Dict[str, Any]):
        src = config.get("src_lang")
        tgt = config.get("tgt_lang")
        if src or tgt:
            self.translator.set_languages(
                src=src or self.translator._src_lang,
                tgt=tgt or self.translator._tgt_lang,
            )
            logger.info("Languages: %s -> %s", src or "auto", tgt or "en")

    async def on_voice_mode_change(self, mode: str):
        self._voice_mode = mode
        if mode == "speed":
            if settings.TTS_ENGINE != "kokoro":
                logger.info("Hot-swapping to Kokoro (speed mode)")
                self.tts = TTSFactory.create_engine("kokoro")
        else:
            self.tts = TTSFactory.create()
        logger.info("Voice mode -> %s", mode)

    def _enqueue_or_drop(self, segment: SpeakerSegment):
        if self._pending_segments.full():
            self._segment_metrics["skipped_overflow"] += 1
            try:
                self._pending_segments.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._pending_segments.put_nowait(segment)

    def _drain_all(self):
        self.vad.reset()
        drained = 0
        while not self._pending_segments.empty():
            try:
                self._pending_segments.get_nowait()
                drained += 1
            except asyncio.QueueEmpty:
                break
        if drained:
            logger.debug("Drained %d pending segments", drained)

    async def _send_flush(self):
        await self._send(
            FlushMessage(tab_id=self.session_id).to_message()
        )

    async def _process_loop(self):
        while True:
            try:
                segment = await asyncio.wait_for(
                    self._pending_segments.get(), timeout=1.0
                )
                seg_start = time.monotonic()
                await self._process_segment(segment)
                elapsed = time.monotonic() - seg_start
                if elapsed > _MAX_SEGMENT_BUDGET_SEC:
                    logger.warning(
                        "Segment took %.1fs (budget %.1fs)", elapsed,
                        _MAX_SEGMENT_BUDGET_SEC,
                    )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.exception("Segment processing error: %s", e)

    async def _stats_loop(self):
        while True:
            await asyncio.sleep(5.0)
            try:
                buffered = self.vad.buffered_ms
                pending = self._pending_segments.qsize()
                speakers = self.diarizer.get_speaker_count()
                m = self._segment_metrics
                logger.debug(
                    "Stats: buffered=%dms pending=%d video=%.2f "
                    "speakers=%d proc=%d skip=%d overflow=%d",
                    buffered, pending, self._video_time, speakers,
                    m["processed"], m["skipped_deadline"],
                    m["skipped_overflow"],
                )
            except asyncio.CancelledError:
                break

    async def _process_segment(self, segment: SpeakerSegment):
        seg_start = time.monotonic()
        current_vt = self._video_time
        deadline = segment.end_time - current_vt

        logger.info("Session %s: Processing segment %.2fs - %.2fs (deadline=%.2fs, vt=%.2f)",
                    self.session_id, segment.start_time, segment.end_time, deadline, current_vt)

        if deadline < _SKIP_DEADLINE_SEC:
            self._segment_metrics["skipped_deadline"] += 1
            logger.warning(
                "Skip segment %.2fs (deadline=%.2fs too tight, vt=%.2f)",
                segment.end_time, deadline, current_vt,
            )
            return

        if segment.transcript:
            transcript = segment.transcript
        else:
            stt_deadline = min(0.5, max(0.15, deadline * 0.3))
            audio_for_stt = (
                segment.wav_data or segment.raw_audio_sample or segment.opus_data
            )
            transcript = await self.stt.transcribe(
                audio_data=audio_for_stt,
                timeout=stt_deadline,
            )
            if transcript is None:
                self._segment_metrics["stt_failed"] += 1
                return
            segment.transcript = transcript

        current_vt = self._video_time
        deadline = segment.end_time - current_vt
        if deadline < _SKIP_DEADLINE_SEC:
            self._segment_metrics["skipped_deadline"] += 1
            logger.debug("Skip translation (deadline=%.2fs)", deadline)
            return

        if not segment.transcript.strip():
            return

        trans_deadline = min(0.5, max(0.15, deadline * 0.3))
        target_text = await self.translator.translate(
            text=segment.transcript,
            max_duration_ms=segment.duration_ms,
            speaker=segment.speaker_id,
            energy=segment.energy,
            pitch_variance=segment.pitch_variance,
            timeout=trans_deadline,
        )
        if target_text is None:
            self._segment_metrics["translation_failed"] += 1
            return

        profile = self.profiles.get_or_create(
            session_id=self.session_id,
            speaker=segment.speaker_id,
            audio_sample=segment.raw_audio_sample,
        )

        engine_name = type(self.tts).__name__.lower()
        if "cosyvoice" in engine_name and profile.audio_prompt:
            voice_arg = (
                np.frombuffer(profile.audio_prompt, dtype=np.int16).astype(np.float32) / 32768.0,
                profile.sample_rate,
            )
        else:
            voice_arg = profile.voice_id

        try:
            audio = self.tts.synthesize(
                text=target_text,
                voice=voice_arg,
                emotion=(segment.energy, segment.pitch_variance),
            )
        except Exception as e:
            self._segment_metrics["tts_fallback"] += 1
            logger.warning(
                "TTS failed for %s: %s — fallback to Kokoro",
                segment.speaker_id, e,
            )
            self.tts = TTSFactory.create_engine("kokoro")
            audio = self.tts.synthesize(
                text=target_text,
                voice=profile.voice_id,
                emotion=(segment.energy, segment.pitch_variance),
            )

        aligned = self.aligner.fit(
            audio=audio,
            target_duration_ms=segment.duration_ms,
        )

        await self._send(
            DubChunkMessage(
                tab_id=self.session_id,
                speaker_id=segment.speaker_id,
                start_video_time=segment.start_time,
                end_video_time=segment.end_time,
                opus_data=aligned,
            ).to_message()
        )

        total_ms = (time.monotonic() - seg_start) * 1000
        self._segment_metrics["processed"] += 1
        self._segment_metrics["total_latency_ms"] += total_ms
        logger.info(
            "Segment %s done in %.0fms: %r -> %r",
            segment.speaker_id, total_ms,
            segment.transcript[:35], target_text[:35],
        )

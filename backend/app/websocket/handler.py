from __future__ import annotations

import asyncio
import json
import logging
from typing import Dict, Optional
from fastapi import WebSocket, WebSocketDisconnect
from ..config import settings
from ..pipeline.orchestrator import DubbingOrchestrator
from .protocol import CineDubMessage, DubChunkMessage

logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self):
        self._sessions: Dict[str, "SessionState"] = {}

    async def connect(self, session_id: str, ws: WebSocket):
        await ws.accept()
        state = SessionState(session_id=session_id, ws=ws)
        self._sessions[session_id] = state
        logger.info(
            "Session %s connected (active: %d)",
            session_id, len(self._sessions),
        )
        await state.orchestrator.start()
        await self._send_status(state, "connected", 0)

    async def disconnect(self, session_id: str):
        state = self._sessions.pop(session_id, None)
        if state:
            await state.orchestrator.shutdown()
            logger.info(
                "Session %s disconnected (active: %d)",
                session_id, len(self._sessions),
            )

    async def reconnect_or_disconnect(self, session_id: str):
        # This method is now simplified as the main loop in main.py handles reconnections/disconnects
        await self.disconnect(session_id)

    async def handle_message(self, session_id: str, raw: str):
        state = self._sessions.get(session_id)
        if not state:
            logger.warning("Message for unknown session %s", session_id)
            return

        msg = CineDubMessage.from_json(raw)

        if msg.type == "audio_chunk":
            pcm_hex = msg.data.get("pcm", "")
            if not pcm_hex:
                opus_hex = msg.data.get("opus_data", "")
                pcm_bytes = bytes.fromhex(opus_hex)
            else:
                pcm_bytes = self._base64_to_bytes(pcm_hex)
            await state.orchestrator.on_audio_chunk(
                pcm=pcm_bytes,
                video_time=msg.data["video_time"],
                sample_rate=msg.data.get("sample_rate", 16000),
            )

        elif msg.type == "seek":
            await state.orchestrator.on_seek(video_time=msg.data["video_time"])

        elif msg.type == "pause":
            await state.orchestrator.on_pause()

        elif msg.type == "resume":
            await state.orchestrator.on_resume(
                video_time=msg.data["video_time"]
            )

        elif msg.type == "speed_change":
            await state.orchestrator.on_speed_change(rate=msg.data["rate"])

        elif msg.type == "subtitle_payload":
            await state.orchestrator.on_subtitle_payload(msg.data)

        elif msg.type == "config":
            await state.orchestrator.on_config_update(msg.data)

        elif msg.type == "voice_mode":
            mode = msg.data.get("mode", "fidelity")
            await state.orchestrator.on_voice_mode_change(mode)
            logger.info("Session %s voice mode -> %s", session_id, mode)
            await self._send_status(state, f"voice_mode:{mode}", 0)

        elif msg.type == "reconnect":
            video_time = msg.data.get("video_time", 0.0)
            await state.orchestrator.on_reconnect(video_time=video_time)
            await self._send_status(state, "reconnected", 0)
            logger.info("Session %s explicit reconnect at %.2f", session_id, video_time)

        else:
            logger.warning("Unknown message type: %s", msg.type)

    async def handle_binary_audio(
        self,
        session_id: str,
        pcm_data: bytes,
        video_time: float,
        sample_rate: int,
    ):
        state = self._sessions.get(session_id)
        if not state:
            return
        await state.orchestrator.on_audio_chunk(
            pcm=pcm_data,
            video_time=video_time,
            sample_rate=sample_rate,
        )

    async def send_dub_chunk(self, session_id: str, chunk: DubChunkMessage):
        state = self._sessions.get(session_id)
        if state:
            await state.ws.send_text(chunk.to_message().to_json())

    async def _send_flush(self, state: "SessionState"):
        await state.ws.send_text(
            CineDubMessage(
                type="flush", tab_id=state.session_id, data={}
            ).to_json()
        )

    async def _send_status(
        self, state: "SessionState", status: str, buffered_ms: int
    ):
        await state.ws.send_text(
            CineDubMessage(
                type="status",
                tab_id=state.session_id,
                data={"state": status, "buffered_ms": buffered_ms},
            ).to_json()
        )

    def _base64_to_bytes(self, b64: str) -> bytes:
        import base64
        try:
            return base64.b64decode(b64)
        except Exception:
            return bytes.fromhex(b64)


class SessionState:
    def __init__(self, session_id: str, ws: WebSocket):
        self.session_id = session_id
        self.ws = ws
        self.orchestrator = DubbingOrchestrator(
            session_id=session_id,
            send_callback=self._send_wrapper,
        )

    async def _send_wrapper(self, msg: CineDubMessage):
        await self.ws.send_text(msg.to_json())

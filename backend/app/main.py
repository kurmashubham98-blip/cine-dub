from __future__ import annotations

import logging
import struct
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .websocket.handler import ConnectionManager

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cine-dub")


manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "cine-dub backend starting — device=%s engine=%s vram=%sGB",
        settings.DEVICE, settings.TTS_ENGINE, settings.VRAM_GB,
    )
    if not settings.GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set — STT will fail")
    if not settings.OPENROUTER_API_KEY:
        logger.warning("OPENROUTER_API_KEY not set — translation fallback will fail")
    yield
    logger.info("cine-dub backend shut down")


app = FastAPI(
    title="cine-dub",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": settings.DEVICE,
        "gpu": settings.GPU_NAME or None,
        "vram_gb": settings.VRAM_GB or None,
        "tts_engine": settings.TTS_ENGINE,
        "version": "0.1.0",
    }


AUDIO_CHUNK_MAGIC = b"CINE_AUDIO"


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(ws: WebSocket, session_id: str):
    await manager.connect(session_id, ws)
    try:
        while True:
            # receive() is the underlying Starlette method that gets the raw event dict
            raw = await ws.receive()
            
            if raw["type"] == "websocket.disconnect":
                logger.info("WebSocket disconnect event for %s", session_id)
                break
                
            if raw["type"] == "websocket.receive":
                if "text" in raw:
                    await manager.handle_message(session_id, raw["text"])
                elif "bytes" in raw:
                    payload = raw["bytes"]
                    # Protocol: [Magic(4)][VT(8)][SR(4)][PCM]
                    if len(payload) >= 16 and payload[:4] == AUDIO_CHUNK_MAGIC[:4]:
                        try:
                            video_time = struct.unpack("<d", payload[4:12])[0]
                            sample_rate = struct.unpack("<I", payload[12:16])[0]
                            pcm_data = payload[16:]
                            await manager.handle_binary_audio(
                                session_id, pcm_data, video_time, sample_rate
                            )
                        except Exception as e:
                            logger.error("Failed to parse binary audio: %s", e)
                    else:
                        logger.warning(
                            "Unknown binary message (%d bytes)", len(payload)
                        )
    except WebSocketDisconnect:
        logger.info("WebSocketDisconnect for %s", session_id)
    except Exception as e:
        logger.exception("Session %s error: %s", session_id, e)
    finally:
        await manager.disconnect(session_id)

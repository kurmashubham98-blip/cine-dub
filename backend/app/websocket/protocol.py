from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


MessageType = Literal[
    "audio_chunk",
    "seek",
    "pause",
    "resume",
    "speed_change",
    "dub_chunk",
    "flush",
    "speaker_update",
    "subtitle_payload",
    "config",
    "status",
    "error",
    "voice_mode",
]


class CineDubMessage:
    type: MessageType
    tab_id: str
    data: dict

    @classmethod
    def from_json(cls, raw: str) -> "CineDubMessage":
        obj = json.loads(raw)
        raw_type = obj.get("type", "")
        return cls(type=raw_type.lower(), tab_id=obj.get("tab_id", ""), data=obj.get("data", {}))

    def __init__(self, type: MessageType, tab_id: str, data: dict):
        self.type = type
        self.tab_id = tab_id
        self.data = data

    def to_json(self) -> str:
        return json.dumps({
            "type": self.type,
            "tab_id": self.tab_id,
            "data": self.data,
        }, separators=(",", ":"))


@dataclass
class AudioChunkMessage:
    tab_id: str
    video_time: float
    sample_rate: int
    opus_data: bytes

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(
            type="audio_chunk",
            tab_id=self.tab_id,
            data={
                "video_time": self.video_time,
                "sample_rate": self.sample_rate,
                "opus_data": self.opus_data.hex(),
            },
        )


@dataclass
class DubChunkMessage:
    tab_id: str
    speaker_id: str
    start_video_time: float
    end_video_time: float
    opus_data: bytes

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(
            type="dub_chunk",
            tab_id=self.tab_id,
            data={
                "speaker_id": self.speaker_id,
                "start_video_time": self.start_video_time,
                "end_video_time": self.end_video_time,
                "opus_data": self.opus_data.hex(),
            },
        )


@dataclass
class SeekMessage:
    tab_id: str
    video_time: float

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(
            type="seek", tab_id=self.tab_id, data={"video_time": self.video_time}
        )


@dataclass
class FlushMessage:
    tab_id: str

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(type="flush", tab_id=self.tab_id, data={})


@dataclass
class SubtitlePayload:
    tab_id: str
    cues: List[Dict[str, Any]]

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(
            type="subtitle_payload",
            tab_id=self.tab_id,
            data={"cues": self.cues},
        )


@dataclass
class SpeakerUpdateMessage:
    tab_id: str
    speaker_id: str

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(
            type="speaker_update",
            tab_id=self.tab_id,
            data={"speaker_id": self.speaker_id},
        )


@dataclass
class VoiceModeMessage:
    tab_id: str
    mode: Literal["fidelity", "speed"]

    def to_message(self) -> CineDubMessage:
        return CineDubMessage(
            type="voice_mode",
            tab_id=self.tab_id,
            data={"mode": self.mode},
        )

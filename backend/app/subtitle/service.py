from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .parser import SubtitleCue, parse_srt, parse_vtt

logger = logging.getLogger(__name__)

_REPLAY_MARGIN_MS = 3000


class SubtitleService:
    def __init__(self):
        self._all_cues: List[Dict[str, Any]] = []
        self._consumed_cues: set = set()

    def ingest(self, data: dict) -> List[Dict[str, Any]]:
        cues: List[Dict[str, Any]] = []

        if "cues" in data:
            cues.extend(data["cues"])

        text = data.get("text", "")
        fmt = data.get("format", "")
        if text and fmt == "vtt":
            parsed = parse_vtt(text)
            for c in parsed:
                cues.append({"text": c.text, "start": c.start_ms, "end": c.end_ms})
        elif text and fmt == "srt":
            parsed = parse_srt(text)
            for c in parsed:
                cues.append({"text": c.text, "start": c.start_ms, "end": c.end_ms})

        if data.get("url"):
            logger.info("Subtitle URL queued for fetch: %s", data["url"])

        new_cues = []
        for cue in cues:
            key = (cue["start"], cue["end"], cue["text"])
            if key not in self._consumed_cues:
                self._consumed_cues.add(key)
                self._all_cues.append(cue)
                new_cues.append(cue)

        if new_cues:
            logger.debug(
                "Ingested %d new subtitle cues (total %d)",
                len(new_cues), len(self._all_cues),
            )

        return new_cues

    def get_cues_for_time(self, video_time_s: float) -> List[Dict[str, Any]]:
        video_time_ms = video_time_s * 1000
        result = []
        for cue in self._all_cues:
            start = cue["start"]
            end = cue["end"]
            if start <= video_time_ms + _REPLAY_MARGIN_MS and end >= video_time_ms - _REPLAY_MARGIN_MS:
                result.append(cue)
        if result:
            logger.debug(
                "Replaying %d cues around t=%.2fs", len(result), video_time_s,
            )
        return result

    def clear(self):
        self._all_cues.clear()
        self._consumed_cues.clear()

    @property
    def count(self) -> int:
        return len(self._all_cues)

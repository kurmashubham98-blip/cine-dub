from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SubtitleCue:
    text: str
    start_ms: float
    end_ms: float


_WEBVTT_TIMESTAMP = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})")
_SRT_TIMESTAMP = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")


def _parse_timestamp(match: re.Match) -> float:
    h, m, s, ms = int(match.group(1)), int(match.group(2)), int(match.group(3)), int(match.group(4))
    return h * 3600000 + m * 60000 + s * 1000 + ms


def parse_vtt(content: str) -> List[SubtitleCue]:
    cues = []
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = _WEBVTT_TIMESTAMP.search(line)
        if m and "-->" in line:
            parts = line.split("-->")
            if len(parts) == 2:
                start = _parse_timestamp(_WEBVTT_TIMESTAMP.search(parts[0]))
                end = _parse_timestamp(_WEBVTT_TIMESTAMP.search(parts[1]))
                i += 1
                text_lines = []
                while i < len(lines) and lines[i].strip():
                    text_lines.append(lines[i].strip())
                    i += 1
                if text_lines:
                    cues.append(SubtitleCue(text=" ".join(text_lines), start_ms=start, end_ms=end))
        i += 1
    return cues


def parse_srt(content: str) -> List[SubtitleCue]:
    cues = []
    blocks = re.split(r"\n\s*\n", content.strip())
    for block in blocks:
        lines = block.splitlines()
        for line in lines:
            m = _SRT_TIMESTAMP.search(line)
            if m and "-->" in line:
                parts = line.split("-->")
                if len(parts) == 2:
                    start = _parse_timestamp(_SRT_TIMESTAMP.search(parts[0]))
                    end = _parse_timestamp(_SRT_TIMESTAMP.search(parts[1]))
                    text_lines = [l for l in lines if _SRT_TIMESTAMP.search(l) is None and not l.strip().isdigit()]
                    if text_lines:
                        cues.append(SubtitleCue(text=" ".join(text_lines), start_ms=start, end_ms=end))
                break
    return cues

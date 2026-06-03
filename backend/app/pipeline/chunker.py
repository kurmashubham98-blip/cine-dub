from __future__ import annotations

import re
from typing import List, Optional


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


class SentenceChunker:
    def __init__(self, max_chars: int = 200):
        self._buffer = ""
        self._max_chars = max_chars

    def feed(self, text: str) -> List[str]:
        self._buffer += text
        sentences = _SENTENCE_BOUNDARY.split(self._buffer)
        complete = []
        for s in sentences[:-1]:
            s = s.strip()
            if s:
                complete.append(s)
        self._buffer = sentences[-1] if sentences else ""

        if len(self._buffer) >= self._max_chars:
            complete.append(self._buffer)
            self._buffer = ""
        return complete

    def flush(self) -> Optional[str]:
        s = self._buffer.strip()
        self._buffer = ""
        return s if s else None

    def reset(self):
        self._buffer = ""

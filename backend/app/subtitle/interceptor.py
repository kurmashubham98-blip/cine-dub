from __future__ import annotations

import logging
from typing import List, Optional

from ..config import settings
from .parser import SubtitleCue, parse_srt, parse_vtt

logger = logging.getLogger(__name__)


class SubtitleInterceptor:
    def parse(self, content: str, fmt: str = "vtt") -> Optional[List[SubtitleCue]]:
        if fmt == "vtt":
            return parse_vtt(content)
        elif fmt == "srt":
            return parse_srt(content)
        logger.warning("Unknown subtitle format: %s", fmt)
        return None

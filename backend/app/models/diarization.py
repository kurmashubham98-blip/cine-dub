from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    speaker_id: str
    start_time: float
    end_time: float
    duration_ms: int
    opus_data: bytes
    raw_audio_sample: Optional[bytes] = None
    wav_data: Optional[bytes] = None
    energy: float = 0.0
    peak_energy: float = 0.0
    pitch_variance: float = 0.0
    video_time: float = 0.0
    transcript: str = ""


class SpeakerCluster:
    def __init__(self, speaker_id: str):
        self.speaker_id = speaker_id
        self.energy_profile: List[float] = []
        self.pitch_profile: List[float] = []
        self.peak_energy: float = 0.0
        self.segment_count: int = 0

    def add_segment(self, segment: SpeakerSegment):
        self.energy_profile.append(segment.energy)
        self.pitch_profile.append(segment.pitch_variance)
        self.peak_energy = max(self.peak_energy, segment.peak_energy)
        self.segment_count += 1

    def distance_to(self, segment: SpeakerSegment) -> float:
        if self.segment_count == 0:
            return float("inf")

        e_mean = np.mean(self.energy_profile)
        p_mean = np.mean(self.pitch_profile) if self.pitch_profile else 0.0
        e_std = max(np.std(self.energy_profile), 0.01)
        p_std = max(np.std(self.pitch_profile), 0.01) if len(self.pitch_profile) > 1 else 0.5

        e_dist = abs(segment.energy - e_mean) / e_std
        p_dist = abs(segment.pitch_variance - p_mean) / p_std if p_mean > 0 else 0.5
        peak_dist = abs(segment.peak_energy - self.peak_energy) / max(self.peak_energy, 0.01)

        return e_dist * 0.5 + p_dist * 0.3 + peak_dist * 0.2


class DiarizationEngine:
    def __init__(self, threshold: float = 2.5):
        self._clusters: Dict[str, SpeakerCluster] = {}
        self._next_id: int = 0
        self._threshold = threshold

    def assign_speaker(self, segment: SpeakerSegment) -> str:
        best_cluster = None
        best_dist = float("inf")

        for cid, cluster in self._clusters.items():
            dist = cluster.distance_to(segment)
            if dist < best_dist:
                best_dist = dist
                best_cluster = cid

        if best_cluster is not None and best_dist < self._threshold:
            self._clusters[best_cluster].add_segment(segment)
            segment.speaker_id = best_cluster
            return best_cluster

        sid = f"SPK_{self._next_id}"
        self._next_id += 1
        cluster = SpeakerCluster(sid)
        cluster.add_segment(segment)
        self._clusters[sid] = cluster
        segment.speaker_id = sid
        logger.debug("New speaker: %s (e=%.3f, pv=%.3f)", sid, segment.energy, segment.pitch_variance)
        return sid

    def get_speaker_count(self) -> int:
        return len(self._clusters)

    def reset(self):
        self._clusters.clear()
        self._next_id = 0

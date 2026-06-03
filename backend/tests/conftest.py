import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import numpy as np
import pytest


@pytest.fixture
def sample_audio_24k() -> bytes:
    sr = 24000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return audio.tobytes()


@pytest.fixture
def sample_audio_16k() -> bytes:
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return audio.tobytes()

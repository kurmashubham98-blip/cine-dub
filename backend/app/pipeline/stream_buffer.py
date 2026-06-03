from __future__ import annotations

import threading
from typing import Optional


class RingBuffer:
    def __init__(self, max_bytes: int = 32000):
        self._buffer = bytearray()
        self._max = max_bytes
        self._lock = threading.Lock()

    def write(self, data: bytes):
        with self._lock:
            self._buffer.extend(data)
            if len(self._buffer) > self._max:
                self._buffer = self._buffer[-self._max:]

    def read(self, n: int = -1) -> bytes:
        with self._lock:
            if n < 0 or n >= len(self._buffer):
                data = bytes(self._buffer)
                self._buffer.clear()
                return data
            data = bytes(self._buffer[:n])
            self._buffer = self._buffer[n:]
            return data

    def peek(self, n: int = -1) -> Optional[bytes]:
        with self._lock:
            if not self._buffer:
                return None
            if n < 0 or n >= len(self._buffer):
                return bytes(self._buffer)
            return bytes(self._buffer[:n])

    def clear(self):
        with self._lock:
            self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)

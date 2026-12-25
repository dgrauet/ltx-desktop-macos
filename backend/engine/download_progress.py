"""Bytes received, speed and stalls of one model download.

huggingface_hub feeds progress bars built from a ``tqdm_class``. ``snapshot_download`` makes two
that count bytes, for all its files together: bytes written to disk, and bytes received.
They are equal with plain HTTP. With Xet, large blocks are written once complete, so the network one
moves first; and it can end lower, because Xet does not transfer the same block twice.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from huggingface_hub.utils import tqdm as hf_tqdm

# Plain HTTP reports blocks of 10 MB, so a slow connection is silent for many seconds.
STALLED_AFTER_S = 30.0
_SPEED_WINDOW_S = 20.0
# A remaining time is given once the speed was about the same in both halves of this window.
_ETA_WINDOW_S = 60.0
_ETA_MIN_WINDOW_S = 30.0
_ETA_MAX_RATIO = 1.5

_WRITTEN = "huggingface_hub.snapshot_download"
_RECEIVED = "huggingface_hub.snapshot_download.transfer"


class DownloadProgress:
    """Progress of one download. Thread-safe: the library downloads files in parallel."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._total: int | None = None
        self._present = 0
        self._counts = {_WRITTEN: 0, _RECEIVED: 0}
        self._position = 0
        now = clock()
        self._last_byte = now
        # (time, position), at most one per second
        self._samples: deque[tuple[float, int]] = deque([(now, 0)])

    def set_plan(self, *, total: int, present: int) -> None:
        """Set what the download is made of.

        Args:
            total: Size of all its files, in bytes.
            present: Part of it that is already on disk and will not be downloaded.
        """
        with self._lock:
            self._total, self._present, self._position = total, present, present
            # What was there before says nothing about the speed.
            self._samples = deque([(self._clock(), present)])

    def finish(self) -> None:
        """Everything is there, whatever the library reported."""
        with self._lock:
            self._position = self._total or 0

    def tqdm_class(self) -> type[hf_tqdm]:
        """Progress bar class for ``snapshot_download``: reports here and displays nothing."""
        add = self._add

        class _Bar(hf_tqdm):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._counter = kwargs.get("name")
                kwargs["disable"] = True
                super().__init__(*args, **kwargs)

            def update(self, n: float | None = 1) -> None:
                add(self._counter, int(n or 0))

        return _Bar

    def _add(self, counter: str | None, n: int) -> None:
        if counter not in self._counts:  # the bar that counts files
            return
        with self._lock:
            now = self._clock()
            # Negative when the server restarts a file from its beginning.
            self._counts[counter] += n
            if n > 0:
                self._last_byte = now
            position = self._present + max(self._counts.values())
            if self._total is not None:
                position = min(position, self._total)
            self._position = max(self._position, position)
            if now - self._samples[-1][0] >= 1:
                self._samples.append((now, self._position))
            while len(self._samples) > 1 and self._samples[1][0] <= now - _ETA_WINDOW_S:
                self._samples.popleft()

    def _position_at(self, when: float) -> int:
        return next((p for t, p in reversed(self._samples) if t <= when), self._samples[0][1])

    def silence_s(self) -> float:
        """Seconds since the last byte, or since the start."""
        with self._lock:
            return self._clock() - self._last_byte

    def _eta(self, now: float, speed: float) -> int | None:
        window = min(now - self._samples[0][0], _ETA_WINDOW_S)
        if self._total is None or window < _ETA_MIN_WINDOW_S:
            return None
        middle = self._position_at(now - window / 2)
        older = middle - self._position_at(now - window)
        recent = self._position - middle
        if min(older, recent) <= 0 or max(older, recent) > _ETA_MAX_RATIO * min(older, recent):
            return None
        average = (older + recent) / window
        if speed * _ETA_MAX_RATIO < average:  # it is slowing down right now
            return None
        return round((self._total - self._position) / average)

    def snapshot(self) -> dict[str, Any]:
        """Current figures, as the API returns them."""
        with self._lock:
            now = self._clock()
            window = min(now - self._samples[0][0], _SPEED_WINDOW_S)
            speed = 0.0
            if window >= 1:
                speed = (self._position - self._position_at(now - window)) / window
            silence = now - self._last_byte
            stalled = silence >= STALLED_AFTER_S and self._position != self._total
            return {
                "progress": self._position / self._total if self._total else 0.0,
                "downloaded_bytes": self._position,
                "total_bytes": self._total,
                "speed_bytes_per_s": 0.0 if stalled else speed,
                "eta_s": None if stalled else self._eta(now, speed),
                "stalled_s": int(silence) if stalled else None,
            }

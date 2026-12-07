"""Replay clock: maps wall-clock time to race time with play/pause/seek/speed control."""

from __future__ import annotations

import time
from collections.abc import Callable

MAX_SPEED = 3600.0


class SimClock:
    def __init__(
        self,
        start: float = 0.0,
        speed: float = 1.0,
        end: float | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self._time_fn = time_fn
        self._end = end
        self._speed = self._check_speed(speed)
        self._base_sim = self._clamp(start)
        self._base_real = time_fn()
        self.playing = False

    @staticmethod
    def _check_speed(speed: float) -> float:
        if not (0 < speed <= MAX_SPEED):
            raise ValueError(f"speed must be in (0, {MAX_SPEED}]")
        return float(speed)

    def _clamp(self, t: float) -> float:
        t = max(t, 0.0)
        return min(t, self._end) if self._end is not None else t

    def now(self) -> float:
        if not self.playing:
            return self._base_sim
        return self._clamp(self._base_sim + (self._time_fn() - self._base_real) * self._speed)

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def finished(self) -> bool:
        return self._end is not None and self.now() >= self._end

    def _rebase(self) -> None:
        self._base_sim = self.now()
        self._base_real = self._time_fn()

    def play(self) -> None:
        if not self.playing:
            self._base_real = self._time_fn()
            self.playing = True

    def pause(self) -> None:
        if self.playing:
            self._rebase()
            self.playing = False

    def set_speed(self, speed: float) -> None:
        speed = self._check_speed(speed)
        self._rebase()
        self._speed = speed

    def seek(self, t: float) -> None:
        self._base_sim = self._clamp(t)
        self._base_real = self._time_fn()

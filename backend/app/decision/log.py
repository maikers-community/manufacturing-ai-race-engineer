"""Human approval of the combined calls: every approve / reject is recorded with the call it
refers to (a snapshot), the race time and an optional note. Kept per session, in memory."""

from __future__ import annotations

import itertools
import threading
import time
from typing import Literal

Verdict = Literal["approved", "rejected"]


class StaleDecision(ValueError):
    """The call changed between showing it and the verdict: the human must see the new one."""


class DecisionLog:
    def __init__(self) -> None:
        self._entries: list[dict] = []
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def record(self, decision: dict, key: str, verdict: Verdict, note: str | None = None) -> dict:
        if decision["key"] != key:
            raise StaleDecision(
                f"The call has changed (now '{decision['headline']}'). Review it again."
            )
        if not decision.get("requires_approval"):
            raise ValueError("This call does not change the plan - nothing to approve.")
        entry = {
            "id": next(self._ids),
            "t": decision["t"],
            "key": key,
            "verdict": verdict,
            "note": (note or "").strip()[:500] or None,
            "action": decision["action"],
            "box_lap": decision["box_lap"],
            "repair": decision["repair"],
            "headline": decision["headline"],
            "driver": decision["driver"],
            "agrees_with_strategy": decision["agrees_with_strategy"],
            "recorded_at_unix": round(time.time(), 3),
        }
        with self._lock:
            self._entries.append(entry)
        return entry

    def entries(self, until_t: float | None = None) -> list[dict]:
        with self._lock:
            out = list(self._entries)
        if until_t is not None:  # after a rewind, verdicts "from the future" are hidden
            out = [e for e in out if e["t"] <= until_t]
        return out

    def latest_for(self, key: str, until_t: float | None = None) -> dict | None:
        for e in reversed(self.entries(until_t)):
            if e["key"] == key:
                return e
        return None

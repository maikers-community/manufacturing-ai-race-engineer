"""Local, append-only feedback records for reviewing race engineer answers."""

from __future__ import annotations

import json
import threading
from pathlib import Path


class AgentFeedbackStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}
        self._rated_ids: set[str] = set()

    def register(self, feedback_id: str, context: dict) -> None:
        with self._lock:
            self._pending[feedback_id] = dict(context)

    def record(self, feedback_id: str, rating: str, comment: str | None = None) -> dict:
        with self._lock:
            if feedback_id in self._rated_ids:
                raise ValueError("Feedback was already recorded for this answer.")
            context = self._pending.pop(feedback_id, None)
            if context is None:
                raise KeyError("This answer is no longer available for feedback.")
            entry = {
                **context,
                "feedback_id": feedback_id,
                "rating": rating,
                "comment": (comment or "").strip()[:500] or None,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._rated_ids.add(feedback_id)
            return entry

    def summary(self) -> dict:
        with self._lock:
            records = []
            if self.path.exists():
                with self.path.open(encoding="utf-8") as file:
                    records = [json.loads(line) for line in file if line.strip()]
            helpful = sum(row["rating"] == "helpful" for row in records)
            unhelpful = sum(row["rating"] == "unhelpful" for row in records)
        count = helpful + unhelpful
        return {
            "total": count,
            "helpful": helpful,
            "unhelpful": unhelpful,
            "helpfulness_rate": round(helpful / count, 3) if count else None,
        }

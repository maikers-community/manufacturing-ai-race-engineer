"""The live simulation session (single active session, shared by all connected clients)."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable

from app.decision.log import DecisionLog
from app.sim.clock import SimClock
from app.sim.engine import RaceSimulator

STANDINGS_FIELDS = (
    "position",
    "class_position",
    "car",
    "class",
    "team",
    "manufacturer",
    "laps",
    "status",
    "in_pit",
    "gap_to_leader",
    "gap_to_class_leader",
    "interval",
    "last_lap_s",
    "pit_stops",
    "driver",
    "stint_laps",
    "lap_progress",
    "track_distance_m",
)

_ids = itertools.count(1)


def compact_race_state(state: dict) -> dict:
    out = dict(state)
    out["standings"] = [{k: s.get(k) for k in STANDINGS_FIELDS} for s in state["standings"]]
    if state.get("focus"):
        out["focus"] = {k: state["focus"].get(k) for k in STANDINGS_FIELDS}
    return out


class SimulationSession:
    def __init__(
        self,
        sim: RaceSimulator,
        speed: float = 10.0,
        start_at: float | None = None,
        time_fn: Callable[[], float] | None = None,
    ):
        self.id = next(_ids)
        self.sim = sim
        start = sim.scenario.start_at_s if start_at is None else start_at
        kwargs = {"time_fn": time_fn} if time_fn else {}
        self.clock = SimClock(start=start, speed=speed, end=sim.duration, **kwargs)
        self.lock = threading.Lock()
        self.decisions = DecisionLog()

    def status(self) -> dict:
        t = self.clock.now()
        return {
            "session_id": self.id,
            "scenario_id": self.sim.scenario.id,
            "t": round(t, 3),
            "playing": self.clock.playing,
            "speed": self.clock.speed,
            "duration_s": self.sim.duration,
            "finished": self.clock.finished,
        }

    def control(self, action: str, value: float | None = None) -> dict:
        with self.lock:
            if action == "play":
                self.clock.play()
            elif action == "pause":
                self.clock.pause()
            elif action == "seek":
                if value is None:
                    raise ValueError("seek requires a value (seconds)")
                self.clock.seek(value)
            elif action == "speed":
                if value is None:
                    raise ValueError("speed requires a value")
                self.clock.set_speed(value)
            else:
                raise ValueError(f"Unknown action '{action}'")
        return self.status()


def _warm_health(session: SimulationSession) -> None:
    try:
        session.sim.health_monitor.advance_to(session.clock.now())
    except Exception:  # noqa: BLE001 - warm-up is best effort; the endpoint reports errors
        pass


class SessionManager:
    def __init__(self) -> None:
        self.current: SimulationSession | None = None

    def start(
        self, sim: RaceSimulator, speed: float, start_at: float | None, autoplay: bool
    ) -> SimulationSession:
        session = SimulationSession(sim, speed=speed, start_at=start_at)
        # the health monitor needs every lap up to the start time: compute it in the
        # background so the first /api/session/health request is fast
        threading.Thread(target=_warm_health, args=(session,), daemon=True).start()
        if autoplay:
            session.clock.play()
        self.current = session
        return session

    def stop(self) -> None:
        self.current = None

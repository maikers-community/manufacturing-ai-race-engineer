"""RaceSimulator: one scenario = real race timeline + synthetic focus-car telemetry + faults."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.data.alkamel import load_laps, load_results, load_weather, race_start_utc
from app.data.catalog import Dataset, get_dataset
from app.decision.engine import decide
from app.pm.model import get_model
from app.pm.monitor import HealthMonitor
from app.sim.car_model import CarModel
from app.sim.history import LapHistory, lap_times, track_info, weather_history
from app.sim.jsonable import jsonable
from app.sim.scenario import Scenario
from app.sim.timeline import FLAG_NAMES, RaceTimeline
from app.sim.track import TrackProfile, build_track
from app.sim.weather import WeatherModel
from app.strategy.engine import StrategyEngine


class DatasetNotAvailable(FileNotFoundError):
    pass


@dataclass
class LoadedRace:
    dataset: Dataset
    laps: pd.DataFrame
    weather: pd.DataFrame
    results: pd.DataFrame
    race_start_utc: float


def load_race_files(dataset: Dataset, raw_dir: Path) -> LoadedRace:
    d = dataset.local_dir(raw_dir)
    if not dataset.is_downloaded(raw_dir):
        raise DatasetNotAvailable(
            f"Dataset '{dataset.id}' not found in {d}. Run: uv run python -m app.data.fetch"
        )
    laps = load_laps(d / dataset.laps_file)
    weather = load_weather(d / dataset.weather_file)
    results = load_results(d / dataset.results_file)
    start = race_start_utc(laps, dataset.local_session_date, dataset.timezone)
    return LoadedRace(dataset, laps, weather, results, start)


@lru_cache(maxsize=4)
def _cached_race(dataset_id: str, raw_dir: str) -> LoadedRace:
    return load_race_files(get_dataset(dataset_id), Path(raw_dir))


@lru_cache(maxsize=4)
def _cached_timeline(dataset_id: str, raw_dir: str) -> RaceTimeline:
    race = _cached_race(dataset_id, raw_dir)
    return RaceTimeline(race.laps, race.results)


@lru_cache(maxsize=4)
def _cached_track(track_id: str) -> TrackProfile:
    return build_track(track_id)


class RaceSimulator:
    def __init__(
        self,
        scenario: Scenario,
        race: LoadedRace | None = None,
        raw_dir: Path | None = None,
    ):
        self.scenario = scenario
        if race is None:
            if raw_dir is None:
                raise ValueError("Either race or raw_dir is required")
            race = _cached_race(scenario.dataset_id, str(raw_dir))
            self.timeline = _cached_timeline(scenario.dataset_id, str(raw_dir))
        else:
            self.timeline = RaceTimeline(race.laps, race.results)
        self.race = race
        if scenario.focus_car not in self.timeline.cars:
            raise ValueError(f"Car #{scenario.focus_car} is not in dataset {race.dataset.id}")
        self.track = _cached_track(race.dataset.track_id)
        self.weather = WeatherModel(race.weather, race.race_start_utc)
        self.car = CarModel(
            self.timeline.cars[scenario.focus_car].laps,
            self.track,
            self.weather,
            scenario.fault_instances(),
            seed=scenario.seed,
        )
        self.focus = scenario.focus_car
        self.focus_class = self.timeline.cars[self.focus].cls
        self.lap_history = LapHistory(self)
        self._health: HealthMonitor | None = None
        self._health_lock = threading.Lock()
        self._strategy: StrategyEngine | None = None

    # ---------------------------------------------------------------- info
    @property
    def duration(self) -> float:
        return self.timeline.duration

    @property
    def failure_time(self) -> float | None:
        return self.car.failure_time

    def info(self) -> dict:
        ct = self.timeline.cars[self.focus]
        return jsonable(
            {
                "scenario": self.scenario.model_dump(),
                "dataset": {"id": self.race.dataset.id, "name": self.race.dataset.name},
                "track": {
                    "id": self.track.track_id,
                    "name": self.track.name,
                    "length_m": self.track.length_m,
                    "sector_bounds_m": list(self.track.sector_bounds_m),
                },
                "duration_s": self.duration,
                "race_start_utc": self.race.race_start_utc,
                "focus_car": {
                    "car": self.focus,
                    "class": ct.cls,
                    "team": ct.team,
                    "manufacturer": ct.manufacturer,
                },
                "cars": len(self.timeline.cars),
                "flag_periods": [
                    {"t": t, "flag": f, "name": FLAG_NAMES.get(f, f)}
                    for t, f in self.timeline.flag_periods
                ],
            }
        )

    # --------------------------------------------------------------- state
    def frame_at(self, t: float) -> dict:
        return jsonable(self.car.frame_at(t))

    def _frozen(self) -> dict[str, float]:
        return {self.focus: self.failure_time} if self.failure_time is not None else {}

    def race_state(self, t: float, cls: str | None = None) -> dict:
        standings = self.timeline.standings(t, cls=cls, frozen=self._frozen())
        ref = self.track.ref_lap_time
        for s in standings:
            if s["car"] == self.focus:
                f = self.car.frame_at(t)
                s["track_distance_m"] = f["lap_distance_m"]
                s["in_pit"] = f["in_pit"]
            elif s["status"] == "running" and not s["in_pit"]:
                s["track_distance_m"] = round(
                    self.track.dist_at_ref_time(s["track_progress"] * ref), 1
                )
            else:
                s["track_distance_m"] = None if s["status"] != "running" else 0.0
        focus = next((s for s in standings if s["car"] == self.focus), None)
        flag = self.timeline.flag_at(t)
        return jsonable(
            {
                "t": round(t, 3),
                "flag": flag,
                "flag_name": FLAG_NAMES.get(flag, flag),
                "weather": self.weather.at(t),
                "focus": focus,
                "standings": standings,
            }
        )

    def events_between(self, t0: float, t1: float, scope: str = "focus") -> list[dict]:
        """Race events in (t0, t1].

        scope='focus': global events + focus car + same-class pit stops (strategy relevant).
        scope='all': everything.
        """
        out: list[dict] = []
        fail_t = self.failure_time
        for e in self.timeline.events_between(t0, t1):
            if e.car == self.focus and fail_t is not None and e.t > fail_t:
                continue  # in this scenario our car is out of the race
            if scope == "focus" and e.car not in (None, self.focus):
                if not (
                    e.type in ("pit_in", "pit_out", "retired")
                    and self.timeline.cars[e.car].cls == self.focus_class
                ):
                    continue
            out.append(e.to_dict())
        for t, wet, intensity in self.weather.rain_changes_between(t0, t1):
            out.append(
                {
                    "t": round(t, 3),
                    "type": "weather",
                    "car": None,
                    "message": "Rain reported" if wet else "Rain stopped",
                    "data": {"raining": wet, "intensity": intensity},
                }
            )
        # focus-car laps
        for ls in self.car.lap_states:
            if t0 < ls.end <= t1 and (fail_t is None or ls.end <= fail_t):
                out.append(
                    {
                        "t": round(ls.end, 3),
                        "type": "lap",
                        "car": self.focus,
                        "message": f"#{self.focus} lap {ls.lap}: {ls.lap_time:.3f}s",
                        "data": {"lap": ls.lap, "lap_time_s": ls.lap_time},
                    }
                )
        if fail_t is not None and t0 < fail_t <= t1:
            f = self.car.failure_fault
            out.append(
                {
                    "t": round(fail_t, 3),
                    "type": "failure",
                    "car": self.focus,
                    "message": f"#{self.focus} FAILURE: {f.spec.failure_mode}",
                    "data": {"fault": f.type, "component": f.spec.component},
                }
            )
        out.sort(key=lambda e: e["t"])
        return jsonable(out)

    # ------------------------------------------------------------- history
    def laps(self, t: float) -> list[dict]:
        return jsonable(self.lap_history.laps_until(t))

    def lap_times(self, t: float, cls: str | None = None) -> dict:
        return jsonable(lap_times(self, t, cls))

    def weather_history(self, t: float, step_s: float = 300.0) -> dict:
        return jsonable(weather_history(self, t, step_s))

    def track_info(self) -> dict:
        return jsonable(track_info(self))

    # ------------------------------------------------- predictive maintenance
    @property
    def health_monitor(self) -> HealthMonitor:
        with self._health_lock:
            if self._health is None:
                self._health = HealthMonitor(self.car, get_model())
            return self._health

    def health(self, t: float, history: bool = True) -> dict:
        """Predictive-maintenance assessment of the focus car from laps completed by t."""
        return jsonable(self.health_monitor.assess(t, history=history))

    # --------------------------------------------------------------- strategy
    @property
    def strategy_engine(self) -> StrategyEngine:
        with self._health_lock:
            if self._strategy is None:
                self._strategy = StrategyEngine(self)
            return self._strategy

    def strategy(self, t: float) -> dict:
        """Strategy assessment at t: race outlook, rival predictions, ranked pit options."""
        return jsonable(self.strategy_engine.assess(t))

    # ---------------------------------------------------------- combined decision
    def decision(self, t: float) -> dict:
        """Combined call at t: health and strategy in one cost model (a proposal for approval).

        Without the predictive-maintenance model the decision falls back to strategy only."""
        try:
            health = self.health_monitor.assess(t, history=False)
        except FileNotFoundError:
            health = None
        strategy = self.strategy_engine.assess(t)
        out = decide(
            health,
            strategy,
            t,
            scheduled_end_s=float(self.race.dataset.scheduled_s),
            speed_factor=self.strategy_engine.priors.get("speed_factor"),
        )
        out["health_available"] = health is not None
        return jsonable(out)

    def truth_at(self, t: float) -> list[dict]:
        """Hidden ground truth of injected faults (for evaluation / debug only)."""
        return jsonable(self.car.truth_at(t))

"""Helpers to simulate any car of any downloaded race and extract its per-lap features.

Used by training (Le Mans 2023) and evaluation (Le Mans 2024 scenarios).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.pm.features import CarFeatureExtractor
from app.sim.car_model import CarModel
from app.sim.engine import _cached_race, _cached_timeline, _cached_track
from app.sim.faults import FaultInstance
from app.sim.weather import WeatherModel

RainWindow = tuple[float, float, float]  # (t_start, t_end, intensity)


@lru_cache(maxsize=32)
def _weather(dataset_id: str, raw_dir: str, rain: tuple[RainWindow, ...] = ()) -> WeatherModel:
    """Real weather of the race, optionally with synthetic rain windows added.

    Rain augmentation lets the model learn wet-weather sensor behaviour from a dry race:
    inside a window it rains with the given intensity and the track cools down a little.
    """
    race = _cached_race(dataset_id, raw_dir)
    w = race.weather
    if rain:
        w = w.copy()
        t = w["time_utc_s"].to_numpy(float) - race.race_start_utc
        for t0, t1, intensity in rain:
            m = (t >= t0) & (t <= t1)
            w.loc[m, "rain_intensity"] = intensity
            w.loc[m, "track_temp_c"] = w.loc[m, "track_temp_c"] - 6.0
            w.loc[m, "air_temp_c"] = w.loc[m, "air_temp_c"] - 1.5
    return WeatherModel(w, race.race_start_utc)


def build_car(
    dataset_id: str,
    car: str,
    faults: list[FaultInstance] | None = None,
    seed: int = 7,
    raw_dir: Path | None = None,
    rain: tuple[RainWindow, ...] = (),
) -> CarModel:
    raw = str(raw_dir or get_settings().raw_dir)
    race = _cached_race(dataset_id, raw)
    tl = _cached_timeline(dataset_id, raw)
    return CarModel(
        tl.cars[car].laps,
        _cached_track(race.dataset.track_id),
        _weather(dataset_id, raw, tuple(rain)),
        faults or [],
        seed=seed,
    )


def cars_of_class(dataset_id: str, cls: str, min_laps: int, raw_dir: Path | None = None):
    tl = _cached_timeline(dataset_id, str(raw_dir or get_settings().raw_dir))
    return sorted(c for c, ct in tl.cars.items() if ct.cls == cls and len(ct.laps) >= min_laps)


@dataclass
class RunSpec:
    dataset_id: str
    car: str
    seed: int
    faults: list[tuple[str, float, float]]  # (type, onset_s, time_to_failure_s)
    t_from: float = 0.0
    t_to: float = float("inf")
    rain: tuple[RainWindow, ...] = ()


@dataclass
class RunData:
    spec: RunSpec
    t_end: np.ndarray  # (n,) end time of each scored lap
    t_mid: np.ndarray  # (n,) mid-lap time (lap averages are time-stamped here)
    context: np.ndarray  # (n, n_context)
    signals: np.ndarray  # (n, n_signals)
    severity: np.ndarray  # (n,) true severity of the (first) injected fault at mid-lap
    contiguous: np.ndarray  # (n,) lap index (to know which scored laps are consecutive)


def extract_run(spec: RunSpec) -> RunData:
    faults = [FaultInstance(t, o, ttf) for t, o, ttf in spec.faults]
    car = build_car(spec.dataset_id, spec.car, faults, spec.seed, rain=spec.rain)
    fx = CarFeatureExtractor(car)
    stop = spec.t_to if car.failure_time is None else min(spec.t_to, car.failure_time)
    t_end, t_mid, ctx, sig, sev, idx = [], [], [], [], [], []
    for i, ls in enumerate(car.lap_states):
        if ls.end < spec.t_from:
            continue
        if ls.end > stop:
            break
        lf = fx.lap(i)
        if not lf.scoreable:
            continue
        t_end.append(lf.t_end)
        t_mid.append((lf.t_start + lf.t_end) / 2)
        ctx.append(lf.context)
        sig.append(lf.signals)
        idx.append(i)
        # true severity averaged over the lap (training labels only)
        sev.append(
            float(np.mean([faults[0].severity(x) for x in np.linspace(ls.start, ls.end, 9)]))
            if faults
            else 0.0
        )
    return RunData(
        spec=spec,
        t_end=np.array(t_end),
        t_mid=np.array(t_mid),
        context=np.array(ctx).reshape(len(ctx), -1),
        signals=np.array(sig).reshape(len(sig), -1),
        severity=np.array(sev),
        contiguous=np.array(idx),
    )

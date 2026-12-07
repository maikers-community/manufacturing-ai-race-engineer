"""Measurements taken from real timing data.

Shared by the offline priors (learned on Le Mans 2023) and the online models, which apply
the same measurements to the current race using only what has happened up to time t.

Units: a *green lap* is the car's normal green-flag lap time. Pit losses are measured as
laps of progress lost against the class field and converted to green-equivalent seconds,
so a stop under a safety car (when everybody is slow) is naturally cheaper.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.sim.car_model import TYRE_CHANGE_PIT_S
from app.sim.timeline import CarTrack, RaceTimeline

NEUTRAL_KINDS = {"SF": "SC", "SC": "SC", "FCY": "FCY"}
MAX_NORMAL_PIT_S = 200.0  # longer pit-lane times are repairs, not strategy stops...
MAX_NEUTRAL_PIT_S = 300.0  # ...except under SC/FCY, where cars queue at the closed pit exit
MIN_NATURAL_STINT = 5  # shorter stints are splash/damage/opportunistic stops
FIELD_WINDOW_S = 30.0


def flag_kind(flag: str) -> str:
    """'green', 'SC', 'FCY' or 'other' (red / chequered)."""
    if flag == "GF":
        return "green"
    return NEUTRAL_KINDS.get(flag, "other")


def neutralisations(tl: RaceTimeline, t_max: float | None = None) -> list[dict]:
    """Safety-car / FCY periods that had started by t_max. `end` is None while ongoing."""
    out = []
    periods = tl.flag_periods
    for i, (t0, f) in enumerate(periods):
        kind = NEUTRAL_KINDS.get(f)
        if t_max is not None and t0 > t_max:
            break
        if kind is None:
            continue
        t1 = periods[i + 1][0] if i + 1 < len(periods) else tl.duration
        ongoing = t_max is not None and t1 > t_max
        out.append(
            {
                "kind": kind,
                "start": float(t0),
                "end": None if ongoing else float(t1),
                "duration_s": None if ongoing else float(t1 - t0),
            }
        )
    return out


def green_seconds(tl: RaceTimeline, t_max: float) -> float:
    """Time under green flag in [0, t_max] (exposure for the neutralisation hazard)."""
    total = 0.0
    periods = tl.flag_periods
    for i, (t0, f) in enumerate(periods):
        if t0 >= t_max:
            break
        t1 = min(periods[i + 1][0] if i + 1 < len(periods) else tl.duration, t_max)
        if f == "GF":
            total += max(t1 - t0, 0.0)
    return total


def progress(ct: CarTrack, t: float) -> float:
    """Laps completed + fraction of the lap in progress (NaN once the car has stopped)."""
    k = int(np.searchsorted(ct.end, t, side="right"))
    if k >= len(ct.end):
        return float("nan")
    s, e = ct.start[k], ct.end[k]
    return k + float(np.clip((t - s) / max(e - s, 1e-6), 0.0, 1.0))


def car_green_lap(ct: CarTrack, n_done: int | None = None, last: int | None = None) -> float:
    """Median green, no-pit lap time of the car (over completed laps, optionally the last N)."""
    g = ct.laps.iloc[:n_done] if n_done is not None else ct.laps
    m = (g["flag"] == "GF") & (g["pit_time_s"] == 0) & (~g["in_pit_at_line"])
    lt = g.loc[m, "lap_time_s"].to_numpy(float)
    if len(lt) == 0:
        return float("nan")
    med = float(np.median(lt))
    lt = lt[lt < med * 1.07]  # traffic / incident laps
    if last:
        lt = lt[-last:]
    return float(np.median(lt)) if len(lt) else med


def class_green_lap(tl: RaceTimeline, cls: str, t_max: float | None = None) -> float:
    vals = []
    for ct in tl.cars.values():
        if ct.cls != cls:
            continue
        n = None if t_max is None else int(np.searchsorted(ct.end, t_max, side="right"))
        v = car_green_lap(ct, n)
        if np.isfinite(v):
            vals.append(v)
    return float(np.median(vals)) if vals else float("nan")


def energy_laps(ct: CarTrack, green_lap: float) -> np.ndarray:
    """Energy used per lap in units of one green lap: (green lap / on-track time)^2.

    Consumption grows with the square of pace, so a safety-car lap at half speed costs about
    a quarter of a green lap. This is why stints can be stretched under a safety car.
    """
    g = ct.laps
    on_track = np.maximum(g["lap_time_s"].to_numpy(float) - g["pit_time_s"].to_numpy(float), 1.0)
    return np.clip(green_lap / on_track, 0.0, 1.0) ** 2


def stint_bounds(ct: CarTrack, n_done: int) -> list[tuple[int, int, bool]]:
    """Stints over the first n_done laps: (first lap idx, last lap idx, ended with a stop)."""
    pit = ct.laps["pit_time_s"].to_numpy(float)[:n_done]
    starts = [0] + [int(i) for i in np.flatnonzero(pit > 0) if i > 0]
    out = []
    for a, b in zip(starts, starts[1:] + [n_done], strict=True):
        if b - 1 >= a:
            out.append((a, b - 1, b < n_done))
    return out


@dataclass
class Stint:
    car: str
    first: int
    last: int
    laps: int
    energy_laps: float
    end_t: float
    end_kind: str  # flag kind when the car entered the pits


def natural_stints(tl: RaceTimeline, cls: str, t_max: float | None = None) -> list[Stint]:
    """Completed stints that ended with a normal green-flag stop (= energy-limited)."""
    out = []
    for car, ct in tl.cars.items():
        if ct.cls != cls:
            continue
        n_done = len(ct.end) if t_max is None else int(np.searchsorted(ct.end, t_max, "right"))
        if n_done < 2:
            continue
        gl = car_green_lap(ct, n_done)
        if not np.isfinite(gl):
            continue
        e = energy_laps(ct, gl)
        pit = ct.laps["pit_time_s"].to_numpy(float)
        for a, b, ended in stint_bounds(ct, n_done):
            if not ended or b + 1 >= len(pit) or pit[b + 1] > MAX_NORMAL_PIT_S:
                continue
            kind = flag_kind(tl.flag_at(float(ct.end[b])))
            if b - a + 1 < MIN_NATURAL_STINT or kind != "green":
                continue
            out.append(
                Stint(car, a, b, b - a + 1, float(e[a : b + 1].sum()), float(ct.end[b]), kind)
            )
    return out


@dataclass
class Stop:
    car: str
    in_lap: int  # lap number at whose end the car entered the pits
    t_in: float
    pit_s: float
    tyres: bool
    kind: str  # flag kind at pit entry: green / SC / FCY
    clean: bool  # the flag did not change while the stop was measured
    lost_laps: float  # progress lost against class cars that did not stop
    available_t: float  # when the measurement could first be made (no future data)


def _pitted_between(ct: CarTrack, a: float, b: float) -> bool:
    pit = ct.laps["pit_time_s"].to_numpy(float) > 0
    starts = ct.start[pit]
    return bool(((starts > a) & (starts < b)).any())


@lru_cache(maxsize=8)
def _all_stops(tl: RaceTimeline, cls: str) -> tuple[Stop, ...]:
    cars = {c: ct for c, ct in tl.cars.items() if ct.cls == cls}
    flag_times = np.array([p[0] for p in tl.flag_periods])
    stops = []
    for car, ct in cars.items():
        g = ct.laps
        pit = g["pit_time_s"].to_numpy(float)
        in_line = g["in_pit_at_line"].to_numpy(bool)
        for j in np.flatnonzero(pit > 0):
            if j < 1 or not in_line[j - 1] or pit[j] > MAX_NEUTRAL_PIT_S:
                continue
            kind = flag_kind(tl.flag_at(float(ct.end[j - 1])))
            if kind == "green" and pit[j] > MAX_NORMAL_PIT_S:
                continue
            a = float(ct.start[j - 1]) - FIELD_WINDOW_S
            b = float(ct.end[j]) + FIELD_WINDOW_S
            others = []
            for oc, o in cars.items():
                if oc == car or _pitted_between(o, a - 60, b + 60):
                    continue
                d = progress(o, b) - progress(o, a)
                if np.isfinite(d):
                    others.append(d)
            mine = progress(ct, b) - progress(ct, a)
            if len(others) < 3 or not np.isfinite(mine):
                continue
            t_in = float(ct.end[j - 1])
            changes = int(np.searchsorted(flag_times, b) - np.searchsorted(flag_times, a))
            stops.append(
                Stop(
                    car=car,
                    in_lap=int(g["lap"].iloc[j - 1]),
                    t_in=t_in,
                    pit_s=float(pit[j]),
                    tyres=bool(pit[j] >= TYRE_CHANGE_PIT_S),
                    kind=kind,
                    clean=changes == 0,
                    lost_laps=float(np.median(others) - mine),
                    available_t=b + 60.0,
                )
            )
    stops.sort(key=lambda s: s.available_t)
    return tuple(stops)


def pit_stops(tl: RaceTimeline, cls: str, t_max: float | None = None) -> list[Stop]:
    """Strategy stops of class cars whose time loss could be measured by t_max."""
    stops = _all_stops(tl, cls)
    if t_max is None:
        return list(stops)
    return [s for s in stops if s.available_t <= t_max]


def neutral_pit_behaviour(
    tl: RaceTimeline, cls: str, budget: float, t_max: float | None = None
) -> list[dict]:
    """For every neutralisation: did each running class car pit during it, by stint fraction?"""
    out = []
    green_laps = {c: car_green_lap(ct) for c, ct in tl.cars.items() if ct.cls == cls}
    for n in neutralisations(tl, t_max):
        if n["end"] is None:
            continue
        t0, t1 = n["start"], n["end"]
        for car, ct in tl.cars.items():
            if ct.cls != cls or ct.last_end < t1 or not np.isfinite(green_laps[car]):
                continue
            k = int(np.searchsorted(ct.end, t0, side="right"))
            if k < 1:
                continue
            bounds = stint_bounds(ct, k)
            a = bounds[-1][0] if bounds else 0
            used = float(energy_laps(ct, green_laps[car])[a:k].sum())
            in_line = ct.laps["in_pit_at_line"].to_numpy(bool)
            pitted = bool(((ct.end > t0) & (ct.end <= t1 + 30) & in_line).any())
            out.append({"kind": n["kind"], "stint_frac": used / budget, "pitted": pitted})
    return out

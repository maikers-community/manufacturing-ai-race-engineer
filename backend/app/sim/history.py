"""History views for the dashboard: lap-by-lap summaries, rival lap times, weather history.

Every function takes the current race time `t` and only returns information that would be
known at that moment (no peeking into the future).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.sim.engine import RaceSimulator

# channel -> aggregation used for the per-lap summary
LAP_AGGREGATES: dict[str, str] = {
    "speed_kph": "max",
    "coolant_temp_c": "max",
    "coolant_pressure_bar": "min",
    "coolant_pump_vibration_g": "max",
    "engine_oil_temp_c": "max",
    "engine_oil_pressure_bar": "min",
    "gearbox_oil_temp_c": "max",
    "gearbox_vibration_g": "max",
    "vibration_chassis_g": "max",
    "ers_battery_temp_c": "max",
    "brake_temp_fl_c": "max",
    "brake_temp_fr_c": "max",
    "brake_temp_rl_c": "max",
    "brake_temp_rr_c": "max",
    "tyre_temp_fl_c": "mean",
    "tyre_temp_fr_c": "mean",
    "tyre_temp_rl_c": "mean",
    "tyre_temp_rr_c": "mean",
    "tyre_pressure_fl_bar": "mean",
    "tyre_pressure_fr_bar": "mean",
    "tyre_pressure_rl_bar": "mean",
    "tyre_pressure_rr_bar": "mean",
    "tyre_wear_pct": "min",
    "virtual_energy_pct": "min",
}
SAMPLES_PER_LAP = 24


class LapHistory:
    """Per-lap summaries of the focus car, computed lazily and cached."""

    def __init__(self, sim: RaceSimulator):
        self.sim = sim
        self._cache: dict[int, dict] = {}

    def _summarise(self, idx: int) -> dict:
        if idx in self._cache:
            return self._cache[idx]
        ls = self.sim.car.lap_states[idx]
        ts = np.linspace(ls.start + 0.5, ls.end - 0.5, SAMPLES_PER_LAP)
        frames = [self.sim.car.frame_at(float(t))["channels"] for t in ts]
        agg = {}
        for ch, how in LAP_AGGREGATES.items():
            vals = np.array([f[ch] for f in frames])
            agg[ch] = round(float(getattr(np, how)(vals)), 3)
        row = {
            "lap": ls.lap,
            "t_end": round(ls.end, 3),
            "lap_time_s": round(ls.lap_time, 3),
            "sectors_s": list(ls.sector_times) if ls.sector_times else None,
            "pit_time_s": round(ls.pit_time, 3),
            "in_pit_at_line": ls.in_pit_at_line,
            "flag": ls.flag,
            "driver": ls.driver,
            "stint": ls.stint,
            "stint_lap": ls.stint_lap,
            "tyre_compound": ls.tyre_compound,
            "tyre_age_laps": round(ls.tyre_age_laps, 2),
            "tyres_changed": ls.tyres_changed,
            "pace": round(ls.pace, 4),
            "energy_used_pct": round(ls.energy_used, 3),
            "channels": agg,
        }
        self._cache[idx] = row
        return row

    def laps_until(self, t: float) -> list[dict]:
        fail_t = self.sim.failure_time
        out = []
        for i, ls in enumerate(self.sim.car.lap_states):
            if ls.end > t or (fail_t is not None and ls.end > fail_t):
                break
            out.append(self._summarise(i))
        return out


def lap_times(sim: RaceSimulator, t: float, cls: str | None = None) -> dict:
    """Lap times of every car (optionally one class) for laps completed by time t."""
    fail_t = sim.failure_time
    cars = {}
    for car, ct in sim.timeline.cars.items():
        if cls and ct.cls != cls:
            continue
        limit = t
        if car == sim.focus and fail_t is not None:
            limit = min(t, fail_t)
        n = int(np.searchsorted(ct.end, limit, side="right"))
        if n == 0:
            continue
        g = ct.laps.iloc[:n]
        cars[car] = {
            "team": ct.team,
            "class": ct.cls,
            "manufacturer": ct.manufacturer,
            "laps": g["lap"].astype(int).tolist(),
            "t_end": g["elapsed_s"].round(3).tolist(),
            "lap_time_s": g["lap_time_s"].round(3).tolist(),
            "pit": ((g["pit_time_s"] > 0) | g["in_pit_at_line"]).tolist(),
            "flag": g["flag"].astype(str).tolist(),
        }
    return {"t": t, "class": cls, "cars": cars}


def weather_history(sim: RaceSimulator, t: float, step_s: float = 300.0) -> dict:
    w = sim.weather
    m = w.t <= t
    if not m.any():
        return {
            "t": [],
            "air_temp_c": [],
            "track_temp_c": [],
            "humidity_pct": [],
            "rain_intensity": [],
        }
    times = w.t[m]
    keep = [0]
    for i in range(1, len(times)):
        if times[i] - times[keep[-1]] >= step_s:
            keep.append(i)
    idx = np.flatnonzero(m)[keep]
    return {
        "t": [round(float(x), 1) for x in w.t[idx]],
        "air_temp_c": [round(float(x), 2) for x in w.cols["air_temp_c"][idx]],
        "track_temp_c": [round(float(x), 2) for x in w.cols["track_temp_c"][idx]],
        "humidity_pct": [round(float(x), 1) for x in w.cols["humidity_pct"][idx]],
        # max rain within each bucket so short showers are not lost by downsampling
        "rain_intensity": [
            float(w.rain[np.flatnonzero(m)[a] : np.flatnonzero(m)[b] + 1].max())
            for a, b in zip(keep, keep[1:] + [len(times) - 1], strict=True)
        ],
    }


def track_info(sim: RaceSimulator, step_m: float = 25.0) -> dict:
    tr = sim.track
    pts = []
    if tr.x is not None:
        for d in np.arange(0.0, tr.length_m, step_m):
            x, y = tr.xy_at(float(d))
            pts.append(
                [
                    round(x, 1),
                    round(y, 1),
                    round(float(d), 1),
                    round(tr.sample(float(d))["speed_kph"], 1),
                ]
            )
    return {
        "id": tr.track_id,
        "name": tr.name,
        "length_m": tr.length_m,
        "sector_bounds_m": list(tr.sector_bounds_m),
        "centerline": pts,  # [x, y, dist_m, reference speed kph]
        "labels": tr.labels,
        "pit_lane": tr.pit_lane,
        "attribution": tr.geometry_source,
    }

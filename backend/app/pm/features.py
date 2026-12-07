"""Per-lap feature extraction for the predictive-maintenance models.

For every completed lap of a car we compute:

* **context** - what the car was asked to do and the conditions it did it in: pace (from
  timing), the pace of the previous laps (thermal history), weather, throttle/speed/rpm,
  tyre compound and age. These *drive* the sensors.
* **signals** - the monitored sensor channels, averaged over the on-track part of the lap.
  A healthy car's signals are predictable from its context; a developing fault is not.
* the result of a **classic threshold check** on the same samples, for comparison.

Only information available at the end of that lap is used: pace is relative to the median
of the clean laps *so far* (an expanding median), never to the whole race.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from app.sim.car_model import CarModel
from app.sim.channels import CHANNELS_BY_NAME, threshold_status

SIGNALS: list[str] = [
    "coolant_temp_c",
    "coolant_pressure_bar",
    "coolant_pump_vibration_g",
    "engine_oil_temp_c",
    "engine_oil_pressure_bar",
    "gearbox_oil_temp_c",
    "gearbox_vibration_g",
    "vibration_chassis_g",
    "ers_battery_temp_c",
    "ers_deploy_kw",
    *[f"brake_temp_{w}_c" for w in ("fl", "fr", "rl", "rr")],
    *[f"tyre_temp_{w}_c" for w in ("fl", "fr", "rl", "rr")],
    *[f"tyre_pressure_{w}_bar" for w in ("fl", "fr", "rl", "rr")],
]

CONTEXT: list[str] = [
    "pace",
    "pace_sq",
    "pace_lag1",
    "pace_lag2",
    "air_temp_c",
    "track_temp_c",
    "throttle_mean",
    "speed_mean",
    "rpm_mean",
    "wet_frac",
    "wet_tyres",
    "wet_tyres_x_wet",
    "tyre_laps",
]

SAMPLES_PER_LAP = 32
MIN_CLEAN_LAPS = 5  # laps needed before the pace reference is trusted
MIN_VALID_FRACTION = 0.7  # share of on-track samples needed to score a lap
THRESHOLD_CHANNELS = [c for c in SIGNALS if c in CHANNELS_BY_NAME]
_LEVEL = {"ok": 0, "warn": 1, "alarm": 2}


@dataclass
class LapFeatures:
    idx: int
    lap: int
    t_start: float
    t_end: float
    flag: str
    scoreable: bool
    reason: str | None = None
    context: np.ndarray | None = None
    signals: np.ndarray | None = None
    # classic threshold check on the same samples
    classic_level: str = "ok"
    classic_warn_t: float | None = None
    classic_alarm_t: float | None = None
    classic_channels: list[str] = field(default_factory=list)


def _expanding_median(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """out[i] = median of values[j] for j <= i where mask[j] (NaN until MIN_CLEAN_LAPS)."""
    seen: list[float] = []
    out = np.full(len(values), np.nan)
    for i, (v, m) in enumerate(zip(values, mask, strict=True)):
        if m:
            bisect.insort(seen, float(v))
        if len(seen) >= MIN_CLEAN_LAPS:
            out[i] = seen[len(seen) // 2]
    return out


class CarFeatureExtractor:
    """Computes LapFeatures for one simulated car, from its frames and its real timing."""

    def __init__(self, car: CarModel, samples_per_lap: int = SAMPLES_PER_LAP):
        self.car = car
        self.samples = samples_per_lap
        ls = car.lap_states
        self.lap_time = np.array([s.lap_time for s in ls])
        self.pit_time = np.array([s.pit_time for s in ls])
        self.in_pit_line = np.array([s.in_pit_at_line for s in ls])
        self.flags = [s.flag for s in ls]
        self.on_track = np.maximum(self.lap_time - self.pit_time, 1.0)
        clean = (
            (np.array(self.flags) == "GF")
            & (self.pit_time == 0)
            & ~self.in_pit_line
            & (np.array([s.lap for s in ls]) > 1)
        )
        self.ref = _expanding_median(self.on_track, clean)
        # laps on the current tyre set (known to the team from its own pit stops)
        tyre_laps = np.zeros(len(ls))
        count = 0.0
        for i, s in enumerate(ls):
            if s.tyres_changed:
                count = 0.0
            tyre_laps[i] = count
            count += 1.0
        self.tyre_laps = tyre_laps

    def __len__(self) -> int:
        return len(self.car.lap_states)

    def pace(self, i: int, ref: float) -> float:
        if i < 0:
            return 1.0
        return float(np.clip(ref / self.on_track[i], 0.2, 1.05))

    def lap(self, i: int) -> LapFeatures:
        ls = self.car.lap_states[i]
        lf = LapFeatures(
            idx=i, lap=ls.lap, t_start=ls.start, t_end=ls.end, flag=ls.flag, scoreable=False
        )
        span = ls.end - ls.start
        ts = ls.start + (np.arange(self.samples) + 0.5) / self.samples * span
        frames = [self.car.frame_at(float(t)) for t in ts]

        # classic threshold check (what a conventional system would have flagged this lap)
        worst = 0
        hit: set[str] = set()
        for t, f in zip(ts, frames, strict=True):
            if f["status"] not in ("running", "pit"):
                continue
            for ch in THRESHOLD_CHANNELS:
                lvl = _LEVEL[threshold_status(ch, f["channels"][ch])]
                if lvl == 0:
                    continue
                hit.add(ch)
                worst = max(worst, lvl)
                if lvl >= 1 and lf.classic_warn_t is None:
                    lf.classic_warn_t = float(t)
                if lvl == 2 and lf.classic_alarm_t is None:
                    lf.classic_alarm_t = float(t)
        lf.classic_level = ("ok", "warn", "alarm")[worst]
        lf.classic_channels = sorted(hit)

        valid = [
            f
            for f in frames
            if f["status"] == "running" and not f["in_pit"] and f["channels"]["speed_kph"] > 1.0
        ]
        ref = self.ref[i]
        if i < 2 or ls.lap <= 2:
            lf.reason = "opening laps"
        elif not np.isfinite(ref):
            lf.reason = "pace reference not established"
        elif self.pit_time[i] > 0 or self.in_pit_line[i]:
            lf.reason = "pit lap"
        elif len(valid) < MIN_VALID_FRACTION * self.samples:
            lf.reason = "not enough on-track samples"
        if lf.reason:
            return lf

        def mean(ch: str) -> float:
            return float(np.mean([f["channels"][ch] for f in valid]))

        pace = self.pace(i, ref)
        wet = float(np.mean([1.0 if f["weather"]["raining"] else 0.0 for f in valid]))
        wet_tyres = 1.0 if valid[-1]["tyre_compound"] == "WET" else 0.0
        ctx = {
            "pace": pace,
            "pace_sq": pace * pace,
            "pace_lag1": self.pace(i - 1, ref),
            "pace_lag2": self.pace(i - 2, ref),
            "air_temp_c": mean("air_temp_c"),
            "track_temp_c": mean("track_temp_c"),
            "throttle_mean": mean("throttle_pct"),
            "speed_mean": mean("speed_kph"),
            "rpm_mean": mean("rpm"),
            "wet_frac": wet,
            "wet_tyres": wet_tyres,
            "wet_tyres_x_wet": wet_tyres * wet,
            "tyre_laps": float(self.tyre_laps[i]),
        }
        lf.context = np.array([ctx[c] for c in CONTEXT])
        lf.signals = np.array([mean(c) for c in SIGNALS])
        lf.scoreable = True
        return lf

"""Trackside weather at race time t, interpolated from the real weather station feed."""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTINUOUS = ["air_temp_c", "track_temp_c", "humidity_pct", "pressure_hpa", "wind_speed_kph"]


class WeatherModel:
    def __init__(self, weather: pd.DataFrame, race_start_utc: float):
        if weather.empty:
            raise ValueError("No weather samples")
        self.t = weather["time_utc_s"].to_numpy(float) - race_start_utc
        self.cols = {c: weather[c].to_numpy(float) for c in CONTINUOUS if c in weather}
        self.wind_dir = weather["wind_direction_deg"].to_numpy(float)
        self.rain = weather["rain_intensity"].to_numpy(float)
        self.race_start_utc = race_start_utc
        self._rain_changes = self._find_rain_changes()

    def at(self, t: float) -> dict:
        out = {c: round(float(np.interp(t, self.t, v)), 2) for c, v in self.cols.items()}
        i = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))
        out["wind_direction_deg"] = float(self.wind_dir[i])
        out["rain_intensity"] = float(self.rain[i])
        out["raining"] = bool(self.rain[i] > 0)
        return out

    def _find_rain_changes(self) -> list[tuple[float, bool, float]]:
        changes = []
        wet = False
        for t, r in zip(self.t, self.rain, strict=True):
            if (r > 0) != wet:
                wet = r > 0
                changes.append((float(t), wet, float(r)))
        return changes

    def rain_changes_between(self, t0: float, t1: float) -> list[tuple[float, bool, float]]:
        return [c for c in self._rain_changes if t0 < c[0] <= t1]

    def wet_fraction(self, t0: float, t1: float) -> float:
        """Fraction of weather samples in [t0, t1] reporting rain (used for track wetness)."""
        m = (self.t >= t0) & (self.t <= t1)
        if not m.any():
            return float(self.at(t1)["raining"])
        return float((self.rain[m] > 0).mean())

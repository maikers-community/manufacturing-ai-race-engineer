"""Rival models built from real timing, using only laps completed by time t.

For every car of a class: current pace, stint so far (in laps and in energy), its own
typical stint length (learned from its earlier stints this race, shrunk towards the
historical prior), and from that a predicted next pit stop (lap and time, with a range).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from app.sim.car_model import TYRE_CHANGE_PIT_S
from app.sim.timeline import RaceTimeline
from app.sim.weather import WeatherModel
from app.strategy import measure as M

PRIOR_WEIGHT = 2.0  # the historical stint prior counts as this many observed stints
RECENT_STINTS = 4
PACE_LAPS = 10
FULL_TANK_FRAC = 0.85


def full_tank(stints: np.ndarray) -> np.ndarray:
    """Stints that used (nearly) a full tank: within 85% of the 90th percentile."""
    if len(stints) == 0:
        return stints
    return stints[stints >= FULL_TANK_FRAC * np.quantile(stints, 0.9)]


@dataclass
class CarSnapshot:
    car: str
    team: str
    manufacturer: str
    position: int  # class position
    status: str  # running / retired / finished
    in_pit: bool
    laps: int
    progress: float  # laps + fraction of the lap in progress
    last_cross_s: float
    pace_s: float  # recent green-flag lap time
    stint_laps: int
    energy_used: float  # energy (in green laps) used since the last stop
    budget: float  # energy per stint, in green laps
    budget_sd: float
    pit_stops: int
    tyre_age_laps: int
    compound: str  # SLICK / WET (inferred from weather at the last tyre change)
    next_pit_lap: int | None
    next_pit_lap_lo: int | None
    next_pit_lap_hi: int | None
    next_pit_t: float | None
    gap_s: float | None = None  # virtual gap to the focus car (+ = ahead of us)

    def to_dict(self) -> dict:
        return asdict(self)


class FieldModel:
    def __init__(self, tl: RaceTimeline, priors: dict, weather: WeatherModel, cls: str):
        self.tl = tl
        self.priors = priors
        self.weather = weather
        self.cls = cls
        b = full_tank(np.asarray(priors["stint_energy_laps"], float))
        self.prior_budget = float(np.median(b))
        # robust spread of the prior (interquartile range -> sd)
        self.prior_sd = float(max((np.quantile(b, 0.75) - np.quantile(b, 0.25)) / 1.35, 0.4))
        self.full_tank_min = FULL_TANK_FRAC * self.prior_budget

    def class_green_lap(self, t: float) -> float:
        v = M.class_green_lap(self.tl, self.cls, t)
        return v if np.isfinite(v) else float(self.priors["green_lap_s"])

    def shrunk_budget(self, own: list[float]) -> tuple[float, float]:
        """Energy per stint: the car's own natural stints this race, shrunk to the prior."""
        # short stints are tactical (re-syncing after a safety car, splash): they say
        # nothing about how far a full tank goes
        own = [x for x in own if x >= self.full_tank_min][-RECENT_STINTS:]
        n = len(own)
        if n == 0:
            return self.prior_budget, self.prior_sd
        mean = (PRIOR_WEIGHT * self.prior_budget + sum(own)) / (PRIOR_WEIGHT + n)
        sd = self.prior_sd if n < 2 else float(np.sqrt((self.prior_sd**2 + np.var(own)) / 2))
        return float(mean), max(sd, 0.4)

    def snapshot(
        self, t: float, frozen: dict[str, float] | None = None, focus: str | None = None
    ) -> list[CarSnapshot]:
        standings = self.tl.standings(t, cls=self.cls, frozen=frozen)
        class_lap = self.class_green_lap(t)
        stints_by_car: dict[str, list[M.Stint]] = {}
        for s in M.natural_stints(self.tl, self.cls, t):
            stints_by_car.setdefault(s.car, []).append(s)
        out = []
        for st in standings:
            car = st["car"]
            ct = self.tl.cars[car]
            n_done = self.tl.car_lap_index(car, t)
            if frozen and car in frozen and t >= frozen[car]:
                n_done = self.tl.car_lap_index(car, frozen[car])
            g = ct.laps.iloc[:n_done]
            pace = M.car_green_lap(ct, n_done, last=PACE_LAPS)
            if not np.isfinite(pace):
                pace = class_lap
            bounds = M.stint_bounds(ct, n_done) if n_done else []
            first = bounds[-1][0] if bounds else 0
            if bounds and bounds[-1][2]:  # last completed lap was a pit-in lap
                first = n_done
            e = M.energy_laps(ct, pace)[:n_done]
            used = float(e[first:n_done].sum())
            stint_laps = n_done - first
            budget, sd = self.shrunk_budget([s.energy_laps for s in stints_by_car.get(car, [])])
            pit = g["pit_time_s"].to_numpy(float)
            tyre_age, compound = self._tyres(ct, pit, n_done)
            running = st["status"] == "running"
            in_pit = bool(st.get("in_pit")) and running
            if in_pit:  # stopping right now: the next stint starts with full energy
                used, stint_laps = 0.0, 0
            nxt = lo = hi = None
            nxt_t = None
            if running:
                remaining = budget - used
                nxt = st["laps"] + max(int(np.floor(remaining)), 0) + (1 if in_pit else 0)
                nxt = max(nxt, st["laps"] + 1)
                lo = max(st["laps"] + int(np.floor(remaining - 1.3 * sd - 1)), st["laps"] + 1)
                hi = max(st["laps"] + int(np.ceil(remaining + 1.3 * sd)), nxt)
                nxt_t = float(st["last_cross_s"]) + (nxt - st["laps"]) * pace
            # where the car is on track right now (live timing loops / GPS on a real pit wall)
            prog = st["laps"] + (min(float(st["lap_progress"]), 0.999) if running else 0.0)
            out.append(
                CarSnapshot(
                    car=car,
                    team=ct.team,
                    manufacturer=ct.manufacturer,
                    position=int(st["class_position"]),
                    status=st["status"],
                    in_pit=in_pit,
                    laps=int(st["laps"]),
                    progress=float(prog),
                    last_cross_s=float(st["last_cross_s"]),
                    pace_s=round(float(pace), 3),
                    stint_laps=int(stint_laps),
                    energy_used=round(used, 3),
                    budget=round(float(budget), 3),
                    budget_sd=round(float(sd), 3),
                    pit_stops=int((pit > 0).sum()),
                    tyre_age_laps=int(tyre_age),
                    compound=compound,
                    next_pit_lap=nxt,
                    next_pit_lap_lo=lo,
                    next_pit_lap_hi=hi,
                    next_pit_t=None if nxt_t is None else round(nxt_t, 1),
                )
            )
        if focus is not None:
            me = next((c for c in out if c.car == focus), None)
            if me is not None and me.status == "running":
                for c in out:
                    if c.status == "running":
                        c.gap_s = round((c.progress - me.progress) * class_lap, 1)
        return out

    def _tyres(self, ct, pit: np.ndarray, n_done: int) -> tuple[int, str]:
        """Tyre age (laps) and compound, inferred like the car model: long stops change tyres,
        and a change made while it was raining fits wets."""
        changes = [i for i in np.flatnonzero(pit >= TYRE_CHANGE_PIT_S)]
        if not changes:
            wet = self.weather.wet_fraction(-600, 0)
            return n_done, "WET" if wet >= 0.5 else "SLICK"
        i = int(changes[-1])
        t0 = float(ct.start[i])
        wet = self.weather.wet_fraction(t0 - 600, t0)
        return n_done - i, "WET" if wet >= 0.5 else "SLICK"


def actual_next_pit_lap(tl: RaceTimeline, car: str, t: float) -> int | None:
    """Ground truth for back-testing: the lap at whose end the car next entered the pits."""
    ct = tl.cars[car]
    n_done = tl.car_lap_index(car, t)
    in_line = ct.laps["in_pit_at_line"].to_numpy(bool)
    pit = ct.laps["pit_time_s"].to_numpy(float)
    for j in range(n_done, len(in_line) - 1):
        if in_line[j] and pit[j + 1] > 0:
            return int(ct.laps["lap"].iloc[j])
    return None

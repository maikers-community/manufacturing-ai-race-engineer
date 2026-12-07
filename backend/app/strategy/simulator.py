"""Monte Carlo simulator for pit-stop timing.

Each sample is one possible future of the race: safety cars / FCYs (from the hazard
model), rain (from the forecast ensemble), lap-time noise, stint lengths and pit-stop
losses. Every class car is simulated lap by lap through that future; our car is
simulated once per candidate decision with the *same* random numbers (common random
numbers), so differences between options come from the decision, not from luck.

Progress is tracked in *green-equivalent seconds*: under a safety car everybody moves at
~half speed, so a lap takes about twice as long in real time, and a pit stop (whose loss
was measured against the field in green-equivalent seconds) is naturally cheaper.

Outcome per car at the horizon: laps of progress, minus the "stop debt" (the share of
the next stop it still owes, given the energy it has used), so a car that has just
stopped is not penalised against one that is about to. At the end of the race there is
no debt: the finishing order is what counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_LAPS = 120
STINT_MID_LAP = 6  # fuel effect is centred on the middle of a typical stint


@dataclass
class SimCar:
    car: str
    progress: float  # laps completed + fraction of the lap in progress
    pace_s: float  # green lap time
    stint_laps: int
    energy_used: float  # green laps of energy since the last stop
    budget: float  # green laps of energy per tank
    budget_sd: float = 0.0
    compound: str = "SLICK"
    tyre_age: int = 0
    running: bool = True


@dataclass
class Params:
    class_green_lap_s: float
    loss_laps: dict[str, np.ndarray]  # "green" / "FCY" / "SC" -> pit loss in laps of progress
    tyre_extra_s: float
    refuel_s: float  # pit time per green lap of energy put back in
    typical_refill: float  # energy refilled at the stops the loss pools were measured on
    fuel_slope_s: float
    noise_sd_s: float
    opp_bins: np.ndarray
    opp_prob: dict[str, np.ndarray]  # "FCY" / "SC" -> P(pit | stint fraction bin)
    rain_slick_penalty: float
    rain_wet_penalty: float
    dry_wet_penalty: float
    weather_pit_prob: float
    tyre_max_age: int
    speed_factor: dict[str, float]
    race_end: bool = False

    @property
    def mean_green_loss_s(self) -> float:
        return float(np.mean(self.loss_laps["green"]) * self.class_green_lap_s)

    @property
    def fixed_stop_s(self) -> float:
        """Green stop cost without the refuelling time (lane transit, stationary overhead)."""
        return max(self.mean_green_loss_s - self.refuel_s * self.typical_refill, 0.0)

    def stop_debt_s(self, used: np.ndarray, budget: np.ndarray) -> np.ndarray:
        """Share of the next stop already 'owed': the fixed part pro rata, plus the time to
        put back the energy used so far."""
        return (used / budget) * self.fixed_stop_s + self.refuel_s * used


@dataclass
class World:
    """Sampled futures on a regular time grid starting at t0."""

    t0: float
    dt: float
    codes: np.ndarray  # (n, S) 0 green / 1 FCY / 2 SC
    ids: np.ndarray  # (n, S) neutralisation id (0 = green)
    rain: np.ndarray  # (n, S) bool
    speed: np.ndarray = field(init=False)  # (n, S) progress per real second
    G: np.ndarray = field(init=False)  # (n, S+1) cumulative green-equivalent seconds

    def __post_init__(self) -> None:
        n, s = self.codes.shape
        self.n, self.steps = n, s
        self.rows = np.arange(n)
        self._flat_off = None

    def set_speed(self, speed_factor: dict[str, float]) -> None:
        lut = np.array([1.0, speed_factor["FCY"], speed_factor["SC"]])
        self.speed = lut[self.codes]
        self.G = np.zeros((self.n, self.steps + 1))
        np.cumsum(self.speed * self.dt, axis=1, out=self.G[:, 1:])
        off = float(self.G[:, -1].max() + 10.0)
        self._off = off
        self._flat = (self.G + (self.rows * off)[:, None]).ravel()

    @property
    def g_horizon(self) -> np.ndarray:
        return self.G[:, -1]

    def time_at(self, g: np.ndarray) -> np.ndarray:
        """Real time at which green-equivalent position g is reached (per sample)."""
        s = self.steps
        idx = np.searchsorted(self._flat, g + self.rows * self._off, side="right") - 1
        idx = np.clip(idx - self.rows * (s + 1), 0, s - 1)
        base = self.G[self.rows, idx]
        t = self.t0 + idx * self.dt + (g - base) / self.speed[self.rows, idx]
        beyond = g >= self.G[:, -1]
        return np.where(beyond, self.t0 + s * self.dt + (g - self.G[:, -1]), t)

    def cell(self, t: np.ndarray) -> np.ndarray:
        return np.clip(((t - self.t0) / self.dt).astype(int), 0, self.steps - 1)


@dataclass
class CarResult:
    score: np.ndarray  # corrected laps of progress at the horizon
    progress: np.ndarray
    stops: np.ndarray
    first_stop_t: np.ndarray
    first_stop_code: np.ndarray  # flag code at our first stop (-1 = no stop)
    first_stop_lap: np.ndarray


def simulate_car(
    world: World,
    car: SimCar,
    p: Params,
    seed: list[int],
    plan_lap: int | None = None,
    commit: bool = False,
) -> CarResult:
    """Simulate one car through every sampled future.

    Default policy (rivals, and every car after its first stop): stop when the energy runs
    out, take a stop under a safety car / FCY with the probability observed in history,
    and change to the right tyre when the weather turns.

    commit: our decision options - no opportunistic SC/FCY stop before the first stop.
    plan_lap: additionally pit at the end of this lap.
    """
    n = world.n
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, MAX_LAPS)) * p.noise_sd_s
    u_opp = rng.random((n, MAX_LAPS))
    u_wx = rng.random((n, MAX_LAPS))
    u_loss = rng.random((n, MAX_LAPS))  # indexed by stop number (same draw for every option)
    budget = np.maximum(car.budget + rng.standard_normal(n) * car.budget_sd, 1.0)

    laps = np.full(n, float(np.floor(car.progress)))
    lap_frac = float(car.progress - np.floor(car.progress))
    used = np.full(n, float(car.energy_used))
    stint = np.full(n, float(car.stint_laps))
    age = np.full(n, float(car.tyre_age))
    wet = np.full(n, car.compound == "WET")
    rows = world.rows

    rain0 = world.rain[:, 0]
    lt_green = car.pace_s + p.fuel_slope_s * (stint - STINT_MID_LAP)  # lap in progress
    mult = _penalty(p, rain0, wet)
    g_start = -lap_frac * lt_green * mult
    g_end = g_start + lt_green * mult
    t_start = np.full(n, world.t0 - lap_frac * car.pace_s)

    score = np.full(n, np.nan)
    prog = np.full(n, np.nan)
    stops = np.zeros(n, int)
    first_t = np.full(n, np.nan)
    first_code = np.full(n, -1)
    first_lap = np.full(n, -1)
    last_pid = np.full(n, -1)
    done = np.zeros(n, bool)
    g_h = world.g_horizon
    loss_pools = [np.sort(p.loss_laps[k]) for k in ("green", "FCY", "SC")]
    opp_tables = [np.zeros(len(p.opp_bins)), p.opp_prob["FCY"], p.opp_prob["SC"]]
    plan = -1 if plan_lap is None else plan_lap

    for k in range(MAX_LAPS):
        cross = ~done & (g_end >= g_h)
        if cross.any():
            frac = np.clip((g_h - g_start) / np.maximum(g_end - g_start, 1e-9), 0.0, 1.0)
            at_h = laps + frac
            debt = 0.0 if p.race_end else p.stop_debt_s(used, budget) / car.pace_s
            prog = np.where(cross, at_h, prog)
            score = np.where(cross, at_h - debt, score)
            done |= cross
        if done.all():
            break
        act = ~done
        t_end = world.time_at(g_end)
        dur = np.maximum(t_end - t_start, 1.0)
        s = np.clip(lt_green / dur, 0.0, 1.0)
        portion = (1.0 - lap_frac) if k == 0 else 1.0
        used = np.where(act, used + portion * s**2, used)
        laps = laps + act
        stint = stint + act
        age = age + act

        c = world.cell(t_end)
        code = world.codes[rows, c]
        pid = world.ids[rows, c]
        rain = world.rain[rows, c]

        forced = used + 1.0 > budget
        planned = laps == plan
        frac_stint = used / budget
        b = np.clip(
            np.searchsorted(p.opp_bins, frac_stint, side="right") - 1, 0, len(p.opp_bins) - 1
        )
        p_opp = np.choose(code, [t[b] for t in opp_tables])
        opp = (code > 0) & (pid != last_pid) & (u_opp[:, k] < p_opp)
        if commit or plan_lap is not None:
            opp &= stops > 0  # committed to the decision for this stint
        wrong = rain != wet
        wx = wrong & (u_wx[:, k] < p.weather_pit_prob)
        pit = act & (forced | planned | opp | wx)

        u_stop = u_loss[rows, np.minimum(stops, MAX_LAPS - 1)]
        loss_laps = np.choose(
            code,
            [
                pool[np.minimum((u_stop * len(pool)).astype(int), len(pool) - 1)]
                for pool in loss_pools
            ],
        )
        tyres = (rain != wet) | (age >= p.tyre_max_age)
        loss_s = (
            loss_laps * p.class_green_lap_s
            + tyres * p.tyre_extra_s
            + p.refuel_s * (used - p.typical_refill)  # a top-up is quicker than a full tank
        )
        loss_s = np.maximum(loss_s, 0.0)

        first = pit & (stops == 0)
        first_t = np.where(first, t_end, first_t)
        first_code = np.where(first, code, first_code)
        first_lap = np.where(first, laps, first_lap)
        stops = stops + pit
        last_pid = np.where(pit, pid, last_pid)
        used = np.where(pit, 0.0, used)
        stint = np.where(pit, 0.0, stint)
        age = np.where(pit & tyres, 0.0, age)
        wet = np.where(pit, rain, wet)

        g_start = np.where(act, g_end, g_start)
        t_start = np.where(act, t_end, t_start)
        lt_green = car.pace_s + p.fuel_slope_s * (stint - STINT_MID_LAP) + noise[:, k]
        lt = lt_green * _penalty(p, rain, wet)
        g_end = np.where(act, g_end + np.where(pit, loss_s, 0.0) + lt, g_end)

    return CarResult(score, prog, stops, first_t, first_code, first_lap)


def _penalty(p: Params, rain: np.ndarray, wet: np.ndarray) -> np.ndarray:
    return 1.0 + np.where(
        rain,
        np.where(wet, p.rain_wet_penalty, p.rain_slick_penalty),
        np.where(wet, p.dry_wet_penalty, 0.0),
    )


def class_position(focus_score: np.ndarray, rival_scores: np.ndarray) -> np.ndarray:
    """1-based class position of our car in every sample."""
    if rival_scores.size == 0:
        return np.ones_like(focus_score)
    return 1 + (rival_scores > focus_score[:, None]).sum(axis=1)

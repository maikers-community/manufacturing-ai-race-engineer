"""Strategy engine building blocks on controlled, synthetic inputs."""

import numpy as np
import pytest

from app.strategy.hazard import NeutralisationModel
from app.strategy.priors import opportunistic_table
from app.strategy.simulator import (
    Params,
    SimCar,
    World,
    class_position,
    simulate_car,
)

DT = 30.0
GREEN_LAP = 200.0


def world(n=8, hours=3.0, sc=(), fcy=(), rain=()) -> World:
    """sc / fcy / rain: (start_s, end_s) windows identical in every sample."""
    steps = int(hours * 3600 / DT)
    codes = np.zeros((n, steps), np.int8)
    ids = np.zeros((n, steps), np.int32)
    wet = np.zeros((n, steps), bool)
    pid = 0
    for code, windows in ((2, sc), (1, fcy)):
        for a, b in windows:
            pid += 1
            codes[:, int(a / DT) : int(b / DT)] = code
            ids[:, int(a / DT) : int(b / DT)] = pid
    for a, b in rain:
        wet[:, int(a / DT) : int(b / DT)] = True
    w = World(0.0, DT, codes, ids, wet)
    w.set_speed({"SC": 0.5, "FCY": 0.65})
    return w


def params(**kw) -> Params:
    base = dict(
        class_green_lap_s=GREEN_LAP,
        loss_laps={
            "green": np.array([70.0 / GREEN_LAP]),
            "SC": np.array([60.0 / GREEN_LAP]),
            "FCY": np.array([20.0 / GREEN_LAP]),
        },
        tyre_extra_s=15.0,
        refuel_s=1.0,
        typical_refill=10.0,
        fuel_slope_s=0.0,
        noise_sd_s=0.0,
        opp_bins=np.array([0.0, 0.25, 0.5, 0.75]),
        opp_prob={"SC": np.zeros(4), "FCY": np.zeros(4)},
        rain_slick_penalty=0.18,
        rain_wet_penalty=0.07,
        dry_wet_penalty=0.05,
        weather_pit_prob=1.0,
        tyre_max_age=100,
        speed_factor={"SC": 0.5, "FCY": 0.65},
    )
    base.update(kw)
    return Params(**base)


def car(**kw) -> SimCar:
    base = dict(
        car="x", progress=10.0, pace_s=GREEN_LAP, stint_laps=0, energy_used=0.0, budget=10.0
    )
    base.update(kw)
    return SimCar(**base)


# ------------------------------------------------------------------ world
def test_world_time_mapping_under_safety_car():
    w = world(sc=[(600, 1200)])
    g = np.full(w.n, 600.0)
    assert np.allclose(w.time_at(g), 600.0)  # green until 600 s
    # 600 s of SC at half speed = 300 green-equivalent seconds
    assert np.allclose(w.time_at(np.full(w.n, 900.0)), 1200.0)
    assert np.allclose(w.time_at(np.full(w.n, 1000.0)), 1300.0)
    # beyond the horizon: green pace
    end = w.G[:, -1]
    assert np.allclose(w.time_at(end + 50), w.t0 + w.steps * DT + 50)


# -------------------------------------------------------------- simulator
def test_green_race_stops_when_energy_runs_out():
    w = world(hours=3.0)
    r = simulate_car(w, car(), params(), [1])
    # 10 800 s / 200 s = 54 laps; a 10-lap tank -> 5 stops; minus the time lost in pits
    assert (r.stops == 5).all()
    assert np.allclose(r.first_stop_lap, 20)  # progress 10 + 10 laps
    assert np.all(r.progress > 10 + 50) and np.all(r.progress < 10 + 54)


def test_safety_car_laps_stretch_the_stint():
    """Under SC (half speed) a lap uses a quarter of the energy."""
    w = world(hours=1.0, sc=[(0, 3600)])
    r = simulate_car(w, car(), params(), [1])
    # 1 h at half speed = 9 laps, 9 * 0.25 = 2.25 laps of energy: no stop needed
    assert (r.stops == 0).all()


def test_same_decision_same_random_numbers_zero_difference():
    w = world(n=50)
    p = params(noise_sd_s=2.0)
    a = simulate_car(w, car(energy_used=4), p, [3, 4], commit=True)
    b = simulate_car(w, car(energy_used=4), p, [3, 4], commit=True)
    assert np.array_equal(a.score, b.score)


def test_boxing_early_under_green_wastes_energy():
    w = world()
    p = params()
    plan = simulate_car(w, car(energy_used=2.0), p, [1], commit=True)
    now = simulate_car(w, car(energy_used=2.0), p, [1], plan_lap=11, commit=True)
    delta = (now.score - plan.score) * GREEN_LAP
    # 80% of a tank thrown away ~ 0.8 x the fixed part of a stop (60 s) ~ -48 s
    assert np.all(delta < -25) and np.all(delta > -80)


def test_boxing_under_fcy_late_in_the_stint_pays():
    w = world(fcy=[(0, 600)])
    p = params()
    plan = simulate_car(w, car(energy_used=8.0, progress=10.2), p, [1], commit=True)
    now = simulate_car(w, car(energy_used=8.0, progress=10.2), p, [1], plan_lap=11, commit=True)
    delta = (now.score - plan.score) * GREEN_LAP
    assert np.all(delta > 25)  # 20 s FCY stop instead of a 70 s green one, minus 2 laps' fuel
    assert (now.first_stop_code == 1).all() and (plan.first_stop_code == 0).all()


def test_rain_triggers_a_wet_tyre_stop_and_slows_the_car():
    dry = simulate_car(world(), car(energy_used=1.0), params(), [1])
    wet = simulate_car(world(rain=[(1000, 10800)]), car(energy_used=1.0), params(), [1])
    assert np.all(wet.progress < dry.progress - 1)
    assert np.all(wet.first_stop_t < 1500)  # pitted for wets right after the rain arrived


def test_stop_debt_only_before_the_finish():
    w = world(hours=1.0)
    c = car(energy_used=5.0)
    mid = simulate_car(w, c, params(), [1])
    end = simulate_car(w, c, params(race_end=True), [1])
    assert np.all(end.score > mid.score)  # at the flag the next stop is not owed
    assert np.allclose(end.score, end.progress)


def test_class_position():
    me = np.array([10.0, 10.0, 12.0])
    rivals = np.array([[11.0, 9.0], [9.0, 8.0], [11.0, 11.5]])
    assert class_position(me, rivals).tolist() == [2, 1, 1]
    assert class_position(me, np.zeros((3, 0))).tolist() == [1, 1, 1]


def test_opportunistic_policy_pits_rivals_under_neutralisation():
    w = world(n=200, sc=[(100, 2000)])
    always = params(opp_prob={"SC": np.ones(4), "FCY": np.ones(4)})
    r = simulate_car(w, car(energy_used=6.0), always, [2])
    assert (r.first_stop_code == 2).all()  # stopped under the safety car
    committed = simulate_car(w, car(energy_used=6.0), always, [2], commit=True)
    assert (committed.first_stop_code != 2).any()  # our committed plan ignores the SC


# ----------------------------------------------------------------- hazard
class _FakeTimeline:
    def __init__(self, periods, duration):
        self.flag_periods = periods
        self.duration = duration


PRIORS = {
    "trained_on": "history",
    "neutral": {
        "green_hours": 20.0,
        "SC": {"count": 3, "durations_s": [1800.0, 3600.0, 5400.0]},
        "FCY": {"count": 5, "durations_s": [180.0, 300.0, 300.0, 420.0, 600.0]},
    },
}


def test_hazard_rate_updates_with_this_race():
    calm = NeutralisationModel(PRIORS, _FakeTimeline([(0.0, "GF")], 36000.0)).state(36000.0)
    busy_periods = [(0.0, "GF")]
    for h in range(1, 9):  # eight FCYs in ten hours
        busy_periods += [(h * 3600.0, "FCY"), (h * 3600.0 + 300, "GF")]
    busy = NeutralisationModel(PRIORS, _FakeTimeline(busy_periods, 36000.0)).state(36000.0)
    assert calm["rate_per_hour"]["FCY"] == pytest.approx(5 / 30.0, rel=1e-3)
    assert busy["observed"]["FCY"] == 8
    assert busy["rate_per_hour"]["FCY"] > 2 * calm["rate_per_hour"]["FCY"]
    p30 = calm["prob_within"]["1800"]["any"]
    assert p30 == pytest.approx(1 - np.exp(-(8 / 30.0) * 0.5), rel=1e-3)


def test_hazard_current_safety_car_and_sampling():
    tl = _FakeTimeline([(0.0, "GF"), (7200.0, "SF")], 40000.0)
    m = NeutralisationModel(PRIORS, tl)
    st = m.state(7200.0 + 2400.0)
    assert st["current"] == "SC" and st["current_since_s"] == 2400.0
    # only the 3600 s and 5400 s safety cars lasted longer than 40 min
    assert st["expected_remaining_s"] == pytest.approx((1200 + 3000) / 2, abs=1)
    codes, ids = m.sample(np.random.default_rng(0), 9600.0, 100, 360, DT)
    assert (codes[:, 0] == 2).all() and (ids[:, 0] == 1).all()
    assert (codes[:, -1] != 2).any()  # it ends in at least some futures


def test_opportunistic_table_is_smoothed():
    rows = [{"kind": "SC", "stint_frac": 0.8, "pitted": True}] * 3
    t = opportunistic_table(rows, "SC")
    assert t[0] == 0.5 and t[3] == pytest.approx(3.5 / 4)

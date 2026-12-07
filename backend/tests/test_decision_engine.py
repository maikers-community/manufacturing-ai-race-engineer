"""Combined decision end to end on the synthetic mini race (real PM model + strategy priors)."""

import dataclasses

import pytest

from app.sim.engine import RaceSimulator
from app.sim.scenario import Scenario
from app.strategy.engine import StrategyEngine

BASE = {"dataset_id": "wec-2024-le-mans-race", "focus_car": "6", "seed": 3}
COOLING = [{"type": "cooling_leak", "onset_s": 1200, "time_to_failure_s": 2400}]


def make_sim(race, faults=(), energy_source="sensor") -> RaceSimulator:
    sim = RaceSimulator(Scenario(id="t", name="t", faults=list(faults), **BASE), race=race)
    sim._strategy = StrategyEngine(sim, samples=80, energy_source=energy_source)
    return sim


@pytest.fixture(scope="module")
def clean(mini_race):
    return make_sim(mini_race)


@pytest.fixture(scope="module")
def cooling(mini_race):
    return make_sim(mini_race, COOLING)


def test_healthy_car_follows_the_strategy_call(clean):
    for t in (1500.0, 2000.0, 2600.0):
        d = clean.decision(t)
        s = clean.strategy(t)
        assert d["health_available"]
        assert d["action"] == s["recommendation"]["action"]
        assert d["strategy"]["headline"] == s["recommendation"]["headline"]
        assert d["repair"] is None and d["driver"] == "strategy" and d["agrees_with_strategy"]
        assert [o["id"] for o in d["options"]] == [o["id"] for o in s["options"]]


def test_cooling_leak_gets_a_repair_before_the_failure(cooling):
    fail_t = cooling.failure_time
    # first critical lap (~3056 s): the failure is predicted ~8 min away
    d = cooling.decision(3100.0)
    assert d["technical"]["kind"] == "failure" and d["technical"]["fault"] == "cooling_leak"
    assert d["repair"]["fault"] == "cooling_leak" and d["requires_approval"]
    assert d["driver"] == "technical"
    assert d["action"] == "BOX_NOW" and not d["agrees_with_strategy"]
    chosen = next(o for o in d["options"] if o["id"] == d["chosen_option"])
    assert chosen["stop_t"] < fail_t
    assert chosen["p_fail_before_stop"] < 0.05
    assert all(o["stop_t"] is None or o["stop_t"] >= 3100.0 - 10 for o in d["options"])
    # a lap earlier the prognosis did not exist yet (status "watch"): no technical call
    assert cooling.decision(2900.0)["repair"] is None
    # the decision is the public outputs combined: it never needs the hidden truth
    assert "truth" not in str(d).lower()


def test_failed_car_has_nothing_left_to_decide(cooling):
    d = cooling.decision(cooling.failure_time + 60)
    assert d["action"] == "NONE" and d["repair"] is None and not d["requires_approval"]


def test_no_future_information(mini_race):
    """Changing every rival lap that starts after t must not change the combined call at t.

    Our own car's later laps are left alone: its synthetic telemetry (Phase 1) scales the
    energy channel over each real stint, so it would move for a reason a real car would not
    have. The health monitor's own no-future test is in test_pm_monitor.py."""
    t = 3100.0
    laps = mini_race.laps.copy()
    later = (laps["start_s"] > t) & (laps["car"].astype(str) != "6")
    laps.loc[later, "lap_time_s"] += 7.0
    laps.loc[later, "s1_s"] += 7.0
    for _car, g in laps.groupby("car"):
        idx = g.index[later[g.index]]
        if len(idx) == 0:
            continue
        shift = 7.0 * (laps.loc[idx, "lap"] - laps.loc[idx, "lap"].min() + 1)
        laps.loc[idx, "elapsed_s"] += shift
        laps.loc[idx, "start_s"] = laps.loc[idx, "elapsed_s"] - laps.loc[idx, "lap_time_s"]
    changed = dataclasses.replace(mini_race, laps=laps)
    # the energy sensor is scaled to the real stints (it would leak them): use timing
    a = make_sim(mini_race, COOLING, energy_source="timing").decision(t)
    b = make_sim(changed, COOLING, energy_source="timing").decision(t)
    assert a["repair"] is not None  # a technical call, not just the strategy one
    assert a == b

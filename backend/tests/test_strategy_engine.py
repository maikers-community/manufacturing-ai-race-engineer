"""Strategy engine end to end on the synthetic mini race (shipped priors from Le Mans 2023)."""

import dataclasses

import numpy as np
import pytest

from app.sim.engine import RaceSimulator
from app.sim.scenario import Scenario
from app.strategy import measure as M
from app.strategy.engine import StrategyEngine
from app.strategy.field import FieldModel, actual_next_pit_lap
from app.strategy.priors import get_priors
from app.strategy.rain import RainForecast

from .conftest import RAIN_WINDOW, SC_WINDOW

BASE = {"dataset_id": "wec-2024-le-mans-race", "focus_car": "6", "seed": 3}


def make_sim(race, faults=()) -> RaceSimulator:
    return RaceSimulator(Scenario(id="t", name="t", faults=list(faults), **BASE), race=race)


@pytest.fixture(scope="module")
def sim(mini_race):
    return make_sim(mini_race)


def test_measurements_from_timing(sim):
    tl = sim.timeline
    n = M.neutralisations(tl)
    assert [x["kind"] for x in n] == ["SC"]
    assert SC_WINDOW[0] - 250 < n[0]["start"] < SC_WINDOW[0] + 250
    ongoing = M.neutralisations(tl, n[0]["start"] + 10)
    assert ongoing[0]["end"] is None  # not over yet at that time
    assert M.green_seconds(tl, n[0]["start"]) == pytest.approx(n[0]["start"])
    ct = tl.cars["6"]
    assert M.progress(ct, float(ct.end[4])) == pytest.approx(5.0)


def test_field_snapshot_predicts_next_stop(sim):
    fm = FieldModel(sim.timeline, get_priors(), sim.weather, "HYPERCAR")
    snaps = fm.snapshot(1000.0, focus="6")
    assert [s.car for s in snaps] == ["7", "6"] or [s.car for s in snaps] == ["6", "7"]
    me = next(s for s in snaps if s.car == "6")
    other = next(s for s in snaps if s.car == "7")
    assert me.gap_s == 0.0 and other.gap_s is not None
    for s in snaps:
        assert s.status == "running" and s.next_pit_lap > s.laps
        assert s.next_pit_lap_lo <= s.next_pit_lap <= s.next_pit_lap_hi
    # car 7 really enters the pits at the end of lap 11
    assert actual_next_pit_lap(sim.timeline, "7", 1000.0) == 11


def test_rain_forecast_observes_the_present_and_is_reproducible(sim):
    fc = RainForecast(sim.weather, get_priors(), seed=3)
    leads = np.array([0.0, 120.0, 7200.0])
    inside = (RAIN_WINDOW[0] + RAIN_WINDOW[1]) / 2
    m = fc.members(inside, leads)
    assert m[:, 0].all()  # it is raining now
    assert np.array_equal(m, fc.members(inside, leads))  # same issue -> same forecast
    # 2 minutes ahead rain is likely; 2 hours ahead (long after this shower) it is not
    assert m[:, 1].mean() > 0.3 and m[:, 1].mean() > 2 * m[:, 2].mean()
    a = fc.summary(1000.0)
    b = fc.summary(1000.0 + 100)  # same 10-minute issue
    assert a["issued_t"] == b["issued_t"] == 600.0
    dry = fc.members(100.0, leads)
    assert not dry[:, 0].any()


def test_assessment_structure(sim):
    a = sim.strategy(1500.0)
    assert a["model"]["priors_from"] == "wec-2023-le-mans-race"
    assert a["focus"]["car"] == "6" and a["focus"]["status"] == "running"
    assert a["options"][0]["id"] == "plan"
    assert {o["id"] for o in a["options"][1:]} <= {f"box_{k}" for k in range(10)}
    for o in a["options"]:
        d = o["delta_s"]
        assert d["p10"] <= d["p50"] <= d["p90"]
        assert 0 <= o["p_better"] <= 1
        assert sum(o["position_dist"].values()) == pytest.approx(1.0, abs=0.01)
    assert a["options"][0]["delta_s"]["mean"] == 0.0
    rec = a["recommendation"]
    assert rec["action"] in ("BOX_NOW", "BOX_EARLY", "STAY_OUT")
    assert rec["headline"] and rec["reasons"] and "Advisory" in rec["advisory"]
    assert len(a["outlook"]) == 19 and a["outlook"][0]["lead_s"] == 0
    assert (
        a["situation"]["pit_loss_s"]["FCY"]["median"]
        < a["situation"]["pit_loss_s"]["green"]["median"]
    )
    assert len(a["assumptions"]) >= 5


def test_cache_never_uses_later_information(sim):
    a = sim.strategy(1531.0)
    assert a["as_of_t"] == 1530.0 and a["t"] == 1531.0
    b = sim.strategy(1539.0)
    assert b["as_of_t"] == 1530.0
    assert sim.strategy(1540.0)["as_of_t"] == 1540.0


def test_failed_car_has_no_options(mini_race):
    s = make_sim(mini_race, [{"type": "cooling_leak", "onset_s": 1200, "time_to_failure_s": 2400}])
    a = s.strategy(3700.0)
    assert a["focus"]["status"] == "retired"
    assert a["options"] == [] and a["recommendation"]["action"] == "NONE"
    assert a["rivals"]  # the outlook for the rest of the field is still there


def test_forced_stop_when_energy_runs_out(sim):
    """Find a moment where the energy sensor says this is the last lap: BOX_NOW."""
    eng = StrategyEngine(sim, samples=60)
    hits = 0
    for t in range(600, 6000, 60):
        a = eng.assess(float(t))
        if a["recommendation"]["action"] == "NONE":
            continue
        if a["focus"]["max_extra_laps"] == 0:
            hits += 1
            assert a["recommendation"]["action"] == "BOX_NOW"
            assert a["options"][0]["label"].startswith("Box this lap")
    assert hits > 0


def test_no_future_information(mini_race):
    """Changing every lap that starts after t must not change the assessment at t."""
    t = 2000.0
    laps = mini_race.laps.copy()
    later = laps["start_s"] > t
    laps.loc[later, "lap_time_s"] += 7.0
    laps.loc[later, "s1_s"] += 7.0
    for _car, g in laps.groupby("car"):
        idx = g.index[later[g.index]]
        shift = 7.0 * (laps.loc[idx, "lap"] - laps.loc[idx, "lap"].min() + 1)
        laps.loc[idx, "elapsed_s"] += shift
        laps.loc[idx, "start_s"] = laps.loc[idx, "elapsed_s"] - laps.loc[idx, "lap_time_s"]
    changed = dataclasses.replace(mini_race, laps=laps)
    a = StrategyEngine(make_sim(mini_race), samples=80, energy_source="timing").assess(t)
    b = StrategyEngine(make_sim(changed), samples=80, energy_source="timing").assess(t)
    for k in ("compute_ms",):
        a.pop(k), b.pop(k)
    assert a == b


def test_energy_source_validation(sim):
    with pytest.raises(ValueError):
        StrategyEngine(sim, energy_source="psychic")

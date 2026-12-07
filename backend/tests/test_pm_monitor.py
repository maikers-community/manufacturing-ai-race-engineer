"""Health monitor on the synthetic mini race, using the shipped model (trained on 2023 data)."""

import pytest

from app.pm.features import CONTEXT, SIGNALS, CarFeatureExtractor
from app.pm.model import get_model
from app.pm.monitor import HealthMonitor
from app.sim.engine import RaceSimulator
from app.sim.scenario import Scenario

BASE = {"dataset_id": "wec-2024-le-mans-race", "focus_car": "6", "seed": 3}
COOLING = [{"type": "cooling_leak", "onset_s": 1200, "time_to_failure_s": 2400}]
DRIFT = [{"type": "sensor_drift_coolant", "onset_s": 1200, "time_to_failure_s": 1200}]


def make_sim(mini_race, faults=()) -> RaceSimulator:
    return RaceSimulator(Scenario(id="t", name="t", faults=list(faults), **BASE), race=mini_race)


@pytest.fixture(scope="module")
def clean(mini_race):
    sim = make_sim(mini_race)
    return sim, sim.health(sim.duration)


@pytest.fixture(scope="module")
def cooling(mini_race):
    sim = make_sim(mini_race, COOLING)
    return sim, sim.health(sim.duration)


def test_features_reasons_and_shapes(mini_race):
    sim = make_sim(mini_race)
    fx = CarFeatureExtractor(sim.car)
    first = fx.lap(0)
    assert not first.scoreable and first.reason == "opening laps"
    pit_lap = next(i for i, ls in enumerate(sim.car.lap_states) if ls.pit_time > 0)
    assert fx.lap(pit_lap).reason == "pit lap"
    ok = fx.lap(7)
    assert ok.scoreable
    assert ok.context.shape == (len(CONTEXT),) and ok.signals.shape == (len(SIGNALS),)
    assert 0.2 <= ok.context[CONTEXT.index("pace")] <= 1.05


def test_clean_race_has_no_alarms(clean):
    sim, h = clean
    assert h["status"] == "ok"
    assert len(h["history"]) == len(sim.car.lap_states)
    assert all(r["status"] == "ok" for r in h["history"])
    assert h["diagnosis"] == [] and h["prognosis"] is None
    assert any(r["scored"] for r in h["history"])
    assert h["model"]["trained_on"] == "wec-2023-le-mans-race"


def test_cooling_leak_detected_diagnosed_and_predicted(cooling):
    sim, h = cooling
    fail_t = sim.failure_time
    assert fail_t == 3600
    hist = h["history"]
    # nothing is assessed after the car has failed
    assert all(r["t"] <= fail_t for r in hist)
    assert h["car_failed"] is True
    first_warning = next(r for r in hist if r["status"] in ("warning", "critical"))
    assert first_warning["t"] < fail_t
    assert first_warning["top_fault"] == "cooling_leak"
    assert h["diagnosis"][0]["fault"] == "cooling_leak"
    assert h["diagnosis"][0]["probability"] > 0.8
    # predicted failure time within 10 minutes of the truth
    preds = [r["predicted_failure_t"] for r in hist if r["predicted_failure_t"]]
    assert preds and abs(preds[-1] - fail_t) < 600
    # explanation: coolant channels are the top contributors
    top = {c["channel"] for c in h["contributors"][:3]}
    assert top & {"coolant_pressure_bar", "coolant_pump_vibration_g", "coolant_temp_c"}


def test_assessment_before_failure_has_prognosis(cooling, mini_race):
    sim = make_sim(mini_race, COOLING)
    h = sim.health(3300)
    assert h["status"] in ("warning", "critical")
    p = h["prognosis"]
    assert p["fault"] == "cooling_leak" and "overheat" in p["failure_mode"].lower()
    assert p["ttf_low_s"] <= p["ttf_s"] <= p["ttf_high_s"]
    assert p["predicted_failure_low_t"] <= 3600 + 300
    assert h["episode"]["first_warning_t"] is not None


def test_sensor_drift_is_not_a_mechanical_failure(mini_race):
    sim = make_sim(mini_race, DRIFT)
    h = sim.health(sim.duration)
    assert h["status"] == "warning"  # worth a look, but nothing is about to break
    assert h["diagnosis"][0]["fault"] == "sensor_drift_coolant"
    assert h["diagnosis"][0]["causes_failure"] is False
    assert h["prognosis"] is None
    assert all(r["status"] != "critical" for r in h["history"])


def test_no_future_information(mini_race):
    """An assessment at t is identical whether or not later laps were already processed."""
    a = make_sim(mini_race, COOLING)
    b = make_sim(mini_race, COOLING)
    b.health(sim_end := b.duration)
    for t in (500.0, 1700.0, 2900.0, 3400.0):
        assert a.health(t) == b.health(t)
    assert sim_end > 3400
    # laps finishing after t are never part of the assessment
    h = a.health(2900.0)
    assert all(r["t"] <= 2900.0 for r in h["history"])


def test_monitor_never_reads_the_hidden_truth(mini_race, monkeypatch):
    sim = make_sim(mini_race, COOLING)

    def forbidden(*a, **k):
        raise AssertionError("health monitor must not read the fault ground truth")

    monkeypatch.setattr(sim.car, "truth_at", forbidden)
    for f in sim.car.faults:
        monkeypatch.setattr(type(f), "truth", forbidden)
    h = HealthMonitor(sim.car, get_model()).assess(3500)
    assert h["status"] in ("warning", "critical")


def test_before_first_lap(mini_race):
    h = make_sim(mini_race).health(10.0)
    assert h["status"] == "ok" and h["lap"] is None and h["history"] == []
    h2 = make_sim(mini_race).health(10.0, history=False)
    assert h2["history"] is None

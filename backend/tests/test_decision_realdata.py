"""Phase 5 acceptance tests: the combined call on the real Le Mans 2024 replay."""

import pytest

from app.config import get_settings
from app.decision.evaluate import evaluate_scenario
from app.sim.engine import RaceSimulator
from app.sim.scenario import load_scenarios
from app.strategy.engine import StrategyEngine

from .conftest import real_data_available

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not real_data_available(),
        reason="real data not downloaded (uv run python -m app.data.fetch)",
    ),
]


def make(sid: str, samples: int = 80) -> RaceSimulator:
    s = get_settings()
    sim = RaceSimulator(load_scenarios(s.scenarios_dir)[sid], raw_dir=s.raw_dir)
    sim._strategy = StrategyEngine(sim, samples=samples)
    return sim


def test_cooling_leak_repair_is_planned_for_the_next_stop_then_forced_early():
    sim = make("lm24-cooling-leak-sc")
    # 6:15 - first predictive-maintenance warning, failure predicted ~7:40
    d = sim.decision(6 * 3600 + 15 * 60 + 3)
    assert d["technical"]["kind"] == "failure" and d["technical"]["fault"] == "cooling_leak"
    assert d["action"] == "STAY_OUT" and d["repair"]["fault"] == "cooling_leak"
    assert d["agrees_with_strategy"] and d["requires_approval"]
    plan = d["options"][0]
    assert plan["stop_t"] < sim.failure_time - 1800 and plan["p_fail_before_stop"] < 0.01
    # 7:03 - nobody repaired it: the planned stop (7:34) would come after the failure
    d = sim.decision(7 * 3600 + 3 * 60 + 20)
    assert d["action"] in ("BOX_NOW", "BOX_EARLY") and not d["agrees_with_strategy"]
    chosen = next(o for o in d["options"] if o["id"] == d["chosen_option"])
    assert chosen["stop_t"] < sim.failure_time
    assert d["options"][0]["p_fail_before_stop"] > 0.5  # the plan would very likely fail


def test_following_the_calls_saves_the_cooling_leak_at_a_planned_stop():
    r = evaluate_scenario(make("lm24-cooling-leak-sc", samples=40), samples=40)
    assert r["saved"] and r["repair_kind"] == "team stop"
    assert r["margin_min"] > 30
    assert r["first_repair_call_t"] < r["repair_t"] < r["failure_t"]


def test_sensor_drift_never_causes_a_stop():
    r = evaluate_scenario(make("lm24-sensor-drift", samples=40), samples=40)
    assert r["failure_t"] is None
    assert r["false_technical_box_calls"] == 0 and r["repair_t"] is None
    assert r["overrides_of_strategy"] == 0
    assert any(c["health"] == "warning" for c in r["calls"])  # it was flagged, just not boxed


def test_healthy_car_decision_is_the_strategy_call():
    sim = make("lm24-baseline")
    for t in (5.5 * 3600, 9 * 3600):
        d = sim.decision(t)
        assert d["technical"]["kind"] in ("none", "watch")
        assert d["action"] == sim.strategy(t)["recommendation"]["action"]
        assert d["repair"] is None

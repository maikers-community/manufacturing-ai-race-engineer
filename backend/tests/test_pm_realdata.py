"""Phase 3 acceptance tests: predictive maintenance on the real Le Mans 2024 race.

The model was trained on Le Mans 2023 only, so 2024 is an unseen test race. All checks
compare the monitor's output (which never sees the fault truth) with the hidden truth.
"""

import pytest

from app.pm.evaluate import evaluate_scenario
from app.pm.model import get_model
from app.pm.train import TRAIN_DATASET, plan_runs
from app.sim.scenario import load_scenarios

from .conftest import real_data_available

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (real_data_available() and real_data_available(TRAIN_DATASET)),
        reason="real data not downloaded (uv run python -m app.data.fetch)",
    ),
]

FAILURE_SCENARIOS = {
    "lm24-cooling-leak-sc": "cooling_leak",
    "lm24-gearbox-night": "gearbox_bearing",
    "lm24-brake-fr-late": "brake_disc_fr",
    "lm24-hybrid-heat": "hybrid_battery_overheat",
    "lm24-slow-puncture": "slow_puncture_rl",
}


@pytest.fixture(scope="module")
def results(real_settings_env):
    from app.config import get_settings

    scenarios = load_scenarios(get_settings().scenarios_dir)
    model = get_model()
    return {sid: evaluate_scenario(sc, model) for sid, sc in scenarios.items()}


@pytest.fixture(scope="module")
def real_settings_env():
    """Make sure the real data dir and the real scenarios are used."""
    from app.config import get_settings
    from app.sim import engine

    get_settings.cache_clear()
    engine._cached_race.cache_clear()
    engine._cached_timeline.cache_clear()
    yield
    get_settings.cache_clear()


def test_training_never_uses_the_test_race():
    healthy, faulty = plan_runs(TRAIN_DATASET)
    assert {r.dataset_id for r in healthy + faulty} == {"wec-2023-le-mans-race"}
    assert len(healthy) >= 20 and len(faulty) >= 50


def test_clean_race_no_false_alarms(results):
    r = results["lm24-baseline"]
    assert r["laps_scored"] > 200  # the whole 24 h, including the night rain and safety cars
    assert r["false_warning_laps"] == 0
    assert r["false_watch_laps"] <= 3


@pytest.mark.parametrize("sid", FAILURE_SCENARIOS)
def test_failures_detected_early_and_correctly(results, sid):
    r = results[sid]
    assert r["false_warning_laps"] == 0, "warning before the fault even started"
    assert r["warning_t"] is not None and r["warning_t"] < r["failure_t"]
    assert r["warning_lead_s"] >= 600  # at least 10 minutes before the failure
    assert r["diagnosis_at_warning"] == FAILURE_SCENARIOS[sid]
    assert r["diagnosis_final"] == FAILURE_SCENARIOS[sid]
    # earlier than a classic threshold system would have alarmed
    assert r["classic_alarm_t"] is None or r["warning_t"] < r["classic_alarm_t"]
    # time-to-failure: reasonably accurate and honest about its uncertainty
    assert r["prognosis_mean_abs_error_pct"] <= 25
    assert r["prognosis_interval_coverage"] >= 0.75


def test_cooling_leak_headline(results):
    """The demo story: >1 h of warning where classic thresholds give ~10 minutes."""
    r = results["lm24-cooling-leak-sc"]
    assert r["warning_lead_s"] >= 3600
    assert r["classic_alarm_lead_s"] is not None and r["classic_alarm_lead_s"] < 1800
    assert r["warning_lead_s"] - r["classic_alarm_lead_s"] >= 2700
    assert r["first_prognosis_covers_truth"] is True


def test_sensor_drift_flagged_as_sensor_problem(results):
    r = results["lm24-sensor-drift"]
    assert r["warning_t"] is not None  # worth checking...
    assert r["diagnosis_at_warning"] == "sensor_drift_coolant"  # ...but it is the sensor
    assert r["critical_t"] is None
    assert r["classic_alarm_t"] is None

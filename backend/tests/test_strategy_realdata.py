"""Phase 4 acceptance tests: strategy priors from Le Mans 2023, back-tested on Le Mans 2024."""

import numpy as np
import pytest

from app.config import get_settings
from app.sim.engine import RaceSimulator, _cached_race, _cached_timeline
from app.sim.scenario import load_scenarios
from app.sim.weather import WeatherModel
from app.strategy import evaluate as E
from app.strategy.priors import TRAIN_DATASET, get_priors, learn

from .conftest import real_data_available

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not (real_data_available() and real_data_available(TRAIN_DATASET)),
        reason="real data not downloaded (uv run python -m app.data.fetch)",
    ),
]


@pytest.fixture(scope="module")
def real():
    get_settings.cache_clear()
    _cached_race.cache_clear()
    _cached_timeline.cache_clear()
    raw = str(get_settings().raw_dir)
    race = _cached_race(E.TEST_DATASET, raw)
    tl = _cached_timeline(E.TEST_DATASET, raw)
    return race, tl, WeatherModel(race.weather, race.race_start_utc), get_priors()


def test_shipped_priors_come_from_2023_and_are_reproducible():
    p = get_priors()
    assert p["trained_on"] == "wec-2023-le-mans-race"
    tl23 = _cached_timeline(TRAIN_DATASET, str(get_settings().raw_dir))
    fresh = learn(tl23, TRAIN_DATASET)
    for k in ("green_lap_s", "fuel_effect_s_per_lap", "speed_factor", "neutral", "pit"):
        assert fresh[k] == p[k], k


def test_priors_are_physically_sensible():
    p = get_priors()
    gl = p["green_lap_s"]
    loss = {k: np.median(v) * gl for k, v in p["pit"]["loss_laps"].items()}
    assert 205 < gl < 220  # Hypercar lap of Le Mans
    assert 55 < loss["green"] < 80
    assert loss["FCY"] < 0.5 * loss["green"]  # FCY stops are the cheap ones
    assert p["fuel_effect_s_per_lap"] < 0  # lighter car, faster laps
    assert abs(p["tyre_age_s_per_lap"]) < 0.05
    assert 11 <= np.median(p["stint_laps"]) <= 13
    assert 0.4 < p["speed_factor"]["SC"] < p["speed_factor"]["FCY"] < 0.8
    assert 0.5 < p["pit"]["refuel_s_per_energy_lap"] < 2.0


def test_rival_pit_prediction_beats_naive(real):
    race, tl, weather, priors = real
    r = E.eval_pit_prediction(tl, priors, weather, step_s=1200.0)
    g, a = r["green_until_stop"], r["all"]
    assert g["n"] > 400
    assert g["mae_laps"] <= 2.5 and g["mae_laps"] < g["naive_mae_laps"]
    assert g["within_1_lap"] >= 0.6
    assert g["range_coverage"] >= 0.7
    assert a["mae_laps"] < a["naive_mae_laps"]


def test_neutralisation_rate_is_calibrated(real):
    _, tl, _, priors = real
    h = E.eval_hazard(tl, priors)
    observed = sum(h["observed"].values())
    assert 0.5 * observed <= h["expected_from_2023_rate"] <= 2 * observed
    assert abs(h["expected_windows_with_start"] - observed) <= 4
    assert h["brier"] < 0.25


def test_pit_loss_prior_matches_2024(real):
    _, tl, _, priors = real
    pl = E.eval_pit_loss(tl, priors)
    assert abs(pl["green"]["prior_median_s"] - pl["green"]["test_median_s"]) < 10
    assert pl["FCY"]["test_median_s"] < 0.5 * pl["green"]["test_median_s"]


def test_rain_forecast_has_skill(real):
    race, tl, weather, priors = real
    r = E.eval_rain(weather, priors, tl.duration)
    assert r["brier_forecast"] < r["brier_climatology"]
    assert r["brier_forecast"] < r["brier_persistence"]


def test_decisions_mostly_agree_with_real_teams():
    d = E.eval_decisions(["6", "7", "50", "51"], samples=80)
    assert d["n"] >= 30
    assert d["all"]["agreement"] >= 0.7


def test_live_engine_on_the_real_race():
    s = get_settings()
    sim = RaceSimulator(load_scenarios(s.scenarios_dir)["lm24-baseline"], raw_dir=s.raw_dir)
    a = sim.strategy(5.5 * 3600)  # green flag, #6 early in a stint with ~10 laps of energy
    assert a["situation"]["flag_kind"] == "green"
    assert a["focus"]["laps_left"] > 6
    assert a["recommendation"]["action"] == "STAY_OUT"
    box_now = next(o for o in a["options"] if o["id"] == "box_0")
    assert box_now["delta_s"]["mean"] < -30  # throwing away most of a tank costs time
    assert len([r for r in a["rivals"] if r["status"] == "running"]) >= 15
    assert a["compute_ms"] < 5000

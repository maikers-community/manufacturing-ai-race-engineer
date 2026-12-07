"""Checks against the REAL 24h of Le Mans 2024 data (skipped if not downloaded)."""

from datetime import UTC, datetime

import numpy as np
import pytest

from app.config import BACKEND_DIR
from app.sim.channels import threshold_status
from app.sim.engine import RaceSimulator
from app.sim.scenario import load_scenarios

from .conftest import REAL_RAW_DIR, real_data_available

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(
        not real_data_available(),
        reason="real data not downloaded: uv run python -m app.data.fetch",
    ),
]

SCENARIOS = load_scenarios(BACKEND_DIR / "app" / "scenarios")


@pytest.fixture(scope="module")
def baseline():
    return RaceSimulator(SCENARIOS["lm24-baseline"], raw_dir=REAL_RAW_DIR)


def test_real_race_facts(baseline):
    tl = baseline.timeline
    assert len(tl.cars) == 62
    assert 24 * 3600 < baseline.duration < 24.2 * 3600
    start = datetime.fromtimestamp(baseline.race.race_start_utc, UTC)
    assert (start.hour, start.minute) == (14, 0)  # 16:00 CEST
    final = tl.standings(baseline.duration + 1)
    assert final[0]["car"] == "50"  # Ferrari #50 won Le Mans 2024
    assert final[0]["laps"] == 311
    assert final[1]["car"] == "7"


def test_real_safety_cars_and_rain(baseline):
    flags = baseline.timeline.flag_periods
    sc = [(t, f) for t, f in flags if f == "SF"]
    assert len(sc) >= 3
    # the long overnight rain neutralisation started around 11h45
    assert any(11.5 * 3600 < t < 12 * 3600 for t, _ in sc)
    assert baseline.weather.wet_fraction(0, baseline.duration) > 0.02


def test_focus_car_stints_realistic(baseline):
    states = baseline.car.lap_states
    assert len(states) == 311
    stints = states[-1].stint
    assert 20 <= stints <= 35
    lens = np.bincount([s.stint for s in states])[1:]
    assert np.median(lens) >= 10  # ~11-13 lap stints at Le Mans
    assert {"SLICK", "WET"} <= {s.tyre_compound for s in states}
    assert 205 < sum(baseline.car.ref_sectors) < 220


def test_clean_race_has_no_engine_alarms(baseline):
    df = baseline.car.frames_range(0, baseline.duration, 60)
    running = df[df.status == "running"]
    for ch in (
        "coolant_temp_c",
        "coolant_pressure_bar",
        "engine_oil_temp_c",
        "gearbox_oil_temp_c",
        "ers_battery_temp_c",
        "tyre_pressure_rl_bar",
    ):
        statuses = running[ch].map(lambda v, c=ch: threshold_status(c, v))
        assert (statuses == "ok").all(), ch
    assert running["speed_kph"].max() <= 345


def test_cooling_scenario_failure_after_real_safety_car():
    sim = RaceSimulator(SCENARIOS["lm24-cooling-leak-sc"], raw_dir=REAL_RAW_DIR)
    assert sim.failure_time == pytest.approx(7.5 * 3600)
    sc_starts = [t for t, f in sim.timeline.flag_periods if f == "SF"]
    # a real safety car is deployed while the leak is developing, before the failure
    assert any(5.5 * 3600 < t < sim.failure_time for t in sc_starts)
    # the traditional temperature alarm is NOT triggered 30 min before failure
    f = sim.frame_at(sim.failure_time - 1800)
    assert threshold_status("coolant_temp_c", f["channels"]["coolant_temp_c"]) == "ok"


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_every_scenario_runs(scenario_id):
    sc = SCENARIOS[scenario_id]
    sim = RaceSimulator(sc, raw_dir=REAL_RAW_DIR)
    for f in sc.faults:
        assert f.onset_s < sim.duration
        assert sc.start_at_s <= f.onset_s
    t = sc.start_at_s + 600
    frame = sim.frame_at(t)
    assert frame["status"] in ("running", "pit")
    assert sim.race_state(t)["focus"]["car"] == sc.focus_car


def test_gaps_always_valid_over_real_race(baseline):
    for t in range(600, int(baseline.duration) + 600, 1800):
        for s in baseline.race_state(t)["standings"]:
            for k in ("gap_to_leader", "gap_to_class_leader", "interval"):
                g = s[k]
                assert g is None or g.get("seconds", 0) >= 0 and g.get("laps", 1) >= 1, (t, s)


def test_track_positions_and_lap_history_on_real_race(baseline):
    t = 7 * 3600
    rs = baseline.race_state(t)
    placed = [s for s in rs["standings"] if s["track_distance_m"] is not None]
    assert len(placed) > 50
    assert all(0 <= s["track_distance_m"] <= baseline.track.length_m for s in placed)
    laps = baseline.laps(3 * 3600)
    assert 45 <= len(laps) <= 52 and laps[-1]["t_end"] <= 3 * 3600

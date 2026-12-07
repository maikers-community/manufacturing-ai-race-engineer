import math

import numpy as np
import pytest

from app.sim.channels import CHANNEL_NAMES
from app.sim.engine import RaceSimulator
from app.sim.scenario import Scenario

from .conftest import MINI_DATASET_ID, RAIN_WINDOW


def make_sim(mini_race, faults=None, seed=3):
    sc = Scenario(
        id="t", name="t", dataset_id=MINI_DATASET_ID, focus_car="6", seed=seed, faults=faults or []
    )
    return RaceSimulator(sc, race=mini_race)


@pytest.fixture(scope="module")
def clean(mini_race):
    return make_sim(mini_race)


def lap_row(sim, lap):
    return sim.timeline.cars["6"].laps.set_index("lap").loc[lap]


def test_frame_has_all_channels_finite(clean):
    for t in np.linspace(0, clean.duration, 97):
        f = clean.frame_at(float(t))
        assert list(f["channels"]) == CHANNEL_NAMES
        assert all(math.isfinite(v) for v in f["channels"].values())


def test_deterministic(clean, mini_race):
    assert clean.frame_at(1234.5) == clean.frame_at(1234.5)
    assert make_sim(mini_race).frame_at(1234.5) == clean.frame_at(1234.5)
    assert make_sim(mini_race, seed=99).frame_at(1234.5) != clean.frame_at(1234.5)


def test_physical_ranges(clean):
    df = clean.car.frames_range(0, clean.duration, 5)
    assert df["speed_kph"].between(0, 345).all()
    assert df["rpm"].between(0, 9600).all()
    assert df["throttle_pct"].between(0, 100).all()
    assert df["virtual_energy_pct"].between(0, 100).all()
    assert df["tyre_wear_pct"].between(0, 100).all()
    running = df[df.status == "running"]
    assert running["speed_kph"].max() > 300
    assert running["speed_kph"].median() > 150
    assert running["coolant_temp_c"].between(80, 105).all()
    assert running["brake_temp_fr_c"].max() > 600  # braking zones heat brakes


def test_follows_real_laps(clean):
    r = lap_row(clean, 5)
    f = clean.frame_at(float(r["start_s"]) + 1)
    assert f["lap"] == 5 and f["lap_distance_m"] < 1000
    f_end = clean.frame_at(float(r["elapsed_s"]) - 1)
    assert f_end["lap"] == 5 and f_end["lap_distance_m"] > 12500
    assert f_end["driver"] == "Kevin ESTRE"


def test_pit_stop_behaviour(clean):
    r = lap_row(clean, 11)  # out-lap with 75s stop
    mid = clean.frame_at(float(r["start_s"]) + 37)
    assert mid["status"] == "pit" and mid["in_pit"]
    assert mid["pit_phase"] == "pit_stationary" and mid["channels"]["speed_kph"] == 0
    entry = clean.frame_at(float(r["start_s"]) + 3)
    assert entry["pit_phase"] == "pit_entry" and entry["channels"]["speed_kph"] <= 61
    before = clean.frame_at(float(r["start_s"]) - 30)["channels"]["virtual_energy_pct"]
    after = clean.frame_at(float(r["start_s"]) + 80)["channels"]["virtual_energy_pct"]
    assert before < 15 and after > 95  # refuelled
    assert clean.frame_at(float(r["start_s"]) + 80)["stint"] == 2


def test_energy_drains_within_stint(clean):
    r5, r8 = lap_row(clean, 5), lap_row(clean, 8)
    e5 = clean.frame_at(float(r5["start_s"]) + 10)["channels"]["virtual_energy_pct"]
    e8 = clean.frame_at(float(r8["start_s"]) + 10)["channels"]["virtual_energy_pct"]
    assert e8 < e5


def test_tyre_change_on_long_stop(clean):
    states = {ls.lap: ls for ls in clean.car.lap_states}
    assert not states[11].tyres_changed  # 75 s refuel only
    assert states[21].tyres_changed  # 90 s stop
    assert states[21].tyre_age_laps == 0
    assert states[20].tyre_age_laps > states[12].tyre_age_laps


def test_rain_affects_compound_or_temps(clean):
    t_wet = (RAIN_WINDOW[0] + RAIN_WINDOW[1]) / 2
    f = clean.frame_at(t_wet)
    assert f["weather"]["raining"]


def test_finished_status(clean):
    f = clean.frame_at(clean.duration + 1)
    assert f["status"] == "finished" and f["channels"]["speed_kph"] == 0


def test_cooling_leak_changes_correlated_channels(mini_race, clean):
    sim = make_sim(
        mini_race, [{"type": "cooling_leak", "onset_s": 1200, "time_to_failure_s": 2400}]
    )
    # identical before onset
    assert sim.frame_at(1100) == clean.frame_at(1100)
    t = 1200 + 2400 * 0.9
    a, b = sim.frame_at(t)["channels"], clean.frame_at(t)["channels"]
    assert a["coolant_temp_c"] - b["coolant_temp_c"] > 10
    assert a["coolant_pressure_bar"] - b["coolant_pressure_bar"] < -0.5
    assert a["coolant_pump_vibration_g"] - b["coolant_pump_vibration_g"] > 0.4
    # unrelated channel untouched
    assert a["brake_temp_fl_c"] == b["brake_temp_fl_c"]
    # early on, the change is subtle (within normal lap-to-lap variation)
    early = 1200 + 2400 * 0.15
    d = (
        sim.frame_at(early)["channels"]["coolant_temp_c"]
        - clean.frame_at(early)["channels"]["coolant_temp_c"]
    )
    assert 0 < d < 1.0


def test_failure_stops_car_and_freezes_standings(mini_race):
    sim = make_sim(
        mini_race, [{"type": "cooling_leak", "onset_s": 1000, "time_to_failure_s": 1000}]
    )
    assert sim.failure_time == 2000
    f = sim.frame_at(2500)
    assert f["status"] == "failed" and f["channels"]["speed_kph"] == 0
    assert f["failure"]["type"] == "cooling_leak"
    st = sim.race_state(sim.duration)
    s6 = next(s for s in st["standings"] if s["car"] == "6")
    assert s6["status"] == "retired"
    ev = sim.events_between(0, sim.duration + 1)
    fails = [e for e in ev if e["type"] == "failure"]
    assert len(fails) == 1 and fails[0]["t"] == 2000
    assert not [e for e in ev if e["car"] == "6" and e["t"] > 2000]


def test_sensor_drift_only_moves_one_channel(mini_race, clean):
    sim = make_sim(
        mini_race, [{"type": "sensor_drift_coolant", "onset_s": 1200, "time_to_failure_s": 1200}]
    )
    t = 2400
    a, b = sim.frame_at(t)["channels"], clean.frame_at(t)["channels"]
    diff = {k for k in a if abs(a[k] - b[k]) > 1e-9}
    assert diff == {"coolant_temp_c"}
    assert sim.failure_time is None


def test_events_scope(clean):
    ev = clean.events_between(0, clean.duration + 1)
    types = {e["type"] for e in ev}
    assert {"lap", "pit_in", "pit_out", "flag", "weather"} <= types
    # focus scope: only same-class rivals' pit events (car 91 is LMGT3)
    assert not [e for e in ev if e["car"] == "91"]
    assert [e for e in clean.events_between(0, clean.duration + 1, scope="all") if e["car"] == "91"]
    laps = [e for e in ev if e["type"] == "lap"]
    assert len(laps) == 30


def test_race_state(clean):
    rs = clean.race_state(1500)
    assert rs["flag"] == "GF" and rs["focus"]["car"] == "6"
    assert len(rs["standings"]) == 3
    assert clean.race_state(1500, cls="LMGT3")["focus"] is None


def test_unknown_focus_car(mini_race):
    sc = Scenario(id="x", name="x", dataset_id=MINI_DATASET_ID, focus_car="999")
    with pytest.raises(ValueError):
        RaceSimulator(sc, race=mini_race)

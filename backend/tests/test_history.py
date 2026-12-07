import pytest

from app.sim.engine import RaceSimulator
from app.sim.history import LAP_AGGREGATES
from app.sim.scenario import Scenario

from .conftest import MINI_DATASET_ID, RAIN_WINDOW


def make_sim(mini_race, faults=None):
    sc = Scenario(
        id="h", name="h", dataset_id=MINI_DATASET_ID, focus_car="6", seed=3, faults=faults or []
    )
    return RaceSimulator(sc, race=mini_race)


@pytest.fixture(scope="module")
def sim(mini_race):
    return make_sim(mini_race)


def test_laps_only_completed_up_to_t(sim):
    ends = [ls.end for ls in sim.car.lap_states]
    t = ends[9] + 5  # 10 laps done
    laps = sim.laps(t)
    assert [lap["lap"] for lap in laps] == list(range(1, 11))
    assert all(lap["t_end"] <= t for lap in laps)
    assert sim.laps(0) == []


def test_lap_summary_contents(sim):
    laps = sim.laps(sim.duration + 1)
    assert len(laps) == 30
    first = laps[0]
    assert set(first["channels"]) == set(LAP_AGGREGATES)
    assert first["channels"]["speed_kph"] > 250
    pit_lap = next(lap for lap in laps if lap["lap"] == 11)
    assert pit_lap["pit_time_s"] == pytest.approx(75)
    assert laps[9]["in_pit_at_line"] is True
    assert pit_lap["stint"] == 2 and pit_lap["stint_lap"] == 0
    # energy is refilled: minimum energy in the in-lap is low, out-lap starts full again
    assert laps[9]["channels"]["virtual_energy_pct"] < 15
    assert laps[11]["channels"]["virtual_energy_pct"] > 80


def test_lap_summary_reveals_fault_trend(mini_race, sim):
    faulty = make_sim(
        mini_race, [{"type": "cooling_leak", "onset_s": 1200, "time_to_failure_s": 4000}]
    )
    clean = sim.laps(5000)
    bad = faulty.laps(5000)
    early = [
        b["channels"]["coolant_pressure_bar"] - c["channels"]["coolant_pressure_bar"]
        for b, c in zip(bad[:5], clean[:5], strict=True)
    ]
    late = (
        bad[-1]["channels"]["coolant_pressure_bar"] - clean[-1]["channels"]["coolant_pressure_bar"]
    )
    assert all(abs(d) < 1e-9 for d in early)  # before onset identical
    assert late < -0.2


def test_laps_stop_at_failure(mini_race):
    faulty = make_sim(
        mini_race, [{"type": "cooling_leak", "onset_s": 500, "time_to_failure_s": 1000}]
    )
    laps = faulty.laps(faulty.duration)
    assert laps and laps[-1]["t_end"] <= 1500


def test_lap_times_by_class_and_time(sim):
    lt = sim.lap_times(1500, "HYPERCAR")
    assert set(lt["cars"]) == {"6", "7"}
    c6 = lt["cars"]["6"]
    assert len(c6["laps"]) == len(c6["lap_time_s"]) == len(c6["pit"]) == len(c6["flag"])
    assert all(t <= 1500 for t in c6["t_end"])
    full = sim.lap_times(sim.duration + 1)
    assert set(full["cars"]) == {"6", "7", "91"}
    assert full["cars"]["6"]["pit"][9] is True and full["cars"]["6"]["pit"][10] is True
    assert "SF" in full["cars"]["6"]["flag"]
    assert sim.lap_times(1)["cars"] == {}


def test_weather_history(sim):
    w = sim.weather_history(RAIN_WINDOW[1] + 600, step_s=300)
    assert len(w["t"]) == len(w["air_temp_c"]) == len(w["rain_intensity"])
    assert w["t"] == sorted(w["t"]) and w["t"][-1] <= RAIN_WINDOW[1] + 600
    assert max(w["rain_intensity"]) > 0
    assert all(b - a >= 299 for a, b in zip(w["t"], w["t"][1:], strict=False))
    early = sim.weather_history(-1000)
    assert early["t"] == []


def test_track_positions_in_race_state(sim):
    rs = sim.race_state(1500)
    for s in rs["standings"]:
        assert s["track_distance_m"] is not None
        assert 0 <= s["track_distance_m"] <= sim.track.length_m
    focus = rs["focus"]
    assert focus["track_distance_m"] == sim.frame_at(1500)["lap_distance_m"]
    # a retired car has no position on track
    end = sim.race_state(sim.duration)
    gt = next(s for s in end["standings"] if s["car"] == "91")
    assert gt["track_distance_m"] is None


def test_track_info(sim):
    ti = sim.track_info()
    assert ti["length_m"] == pytest.approx(13626)
    assert len(ti["centerline"]) > 400
    x, y, d, v = ti["centerline"][10]
    assert d == pytest.approx(250) and 50 < v < 350
    assert any(lb["name"] == "Virage de Mulsanne" for lb in ti["labels"])
    assert "OpenStreetMap" in ti["attribution"]

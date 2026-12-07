import pytest

from app.sim.clock import SimClock
from app.sim.faults import FAULT_TYPES, FaultInstance, combine_effects
from app.sim.weather import WeatherModel

from .conftest import RACE_START_UTC, RAIN_WINDOW

# ----------------------------------------------------------------- weather


def test_weather_interpolation_and_rain(mini_race):
    w = WeatherModel(mini_race.weather, RACE_START_UTC)
    a = w.at(0)
    assert a["air_temp_c"] == pytest.approx(20.0, abs=0.05)
    assert w.at(3600)["air_temp_c"] == pytest.approx(21.0, abs=0.05)
    assert not a["raining"]
    assert w.at((RAIN_WINDOW[0] + RAIN_WINDOW[1]) / 2)["raining"]
    changes = w.rain_changes_between(0, 10_000)
    assert [c[1] for c in changes] == [True, False]
    assert w.wet_fraction(*RAIN_WINDOW) > 0.9 and w.wet_fraction(0, 1000) == 0


# ------------------------------------------------------------------ faults


def test_fault_progress_and_severity():
    f = FaultInstance("cooling_leak", onset_s=1000, time_to_failure_s=1000)
    assert f.progress(500) == 0 and f.severity(1000) == 0
    assert f.progress(1500) == pytest.approx(0.5)
    assert 0 < f.severity(1500) < 0.5  # slow build-up early
    assert f.progress(5000) == 1 and f.severity(5000) == 1
    assert f.failure_time_s == 2000
    sev = [f.severity(t) for t in range(1000, 2001, 50)]
    assert sev == sorted(sev)


def test_fault_effects_multichannel_and_load():
    f = FaultInstance("cooling_leak", 0, 100)
    lo, hi = f.effect(100, load=0.0), f.effect(100, load=1.0)
    assert set(lo) == {
        "coolant_temp_c",
        "coolant_pressure_bar",
        "coolant_pump_vibration_g",
        "engine_oil_temp_c",
    }
    assert lo["coolant_pressure_bar"] < 0 and lo["coolant_temp_c"] > 0
    assert hi["coolant_temp_c"] > lo["coolant_temp_c"]  # load sensitive
    assert hi["coolant_pressure_bar"] == lo["coolant_pressure_bar"]  # not load sensitive
    assert f.effect(-1, 1.0) == {}


def test_sensor_drift_is_single_channel_and_never_fails():
    f = FaultInstance("sensor_drift_coolant", 0, 100)
    assert f.failure_time_s is None
    assert set(f.effect(100, 0.5)) == {"coolant_temp_c"}
    assert f.truth(1e6)["failed"] is False


def test_truth_and_combine():
    a = FaultInstance("cooling_leak", 0, 100)
    b = FaultInstance("sensor_drift_coolant", 0, 100)
    tr = a.truth(50)
    assert tr["active"] and tr["time_to_failure_s"] == 50 and not tr["failed"]
    assert a.truth(100)["failed"]
    total = combine_effects([a, b], 100, 0.0)
    assert total["coolant_temp_c"] == pytest.approx(
        a.effect(100, 0.0)["coolant_temp_c"] + b.effect(100, 0.0)["coolant_temp_c"]
    )


def test_fault_validation():
    with pytest.raises(ValueError):
        FaultInstance("warp_core_breach", 0, 10)
    with pytest.raises(ValueError):
        FaultInstance("cooling_leak", 0, 0)
    assert all(ft.effects for ft in FAULT_TYPES.values())


# ------------------------------------------------------------------- clock


class FakeTime:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_clock_play_pause_speed_seek():
    ft = FakeTime()
    c = SimClock(start=50, speed=10, end=1000, time_fn=ft)
    assert c.now() == 50 and not c.playing
    ft.now += 5
    assert c.now() == 50  # paused by default
    c.play()
    ft.now += 2
    assert c.now() == pytest.approx(70)
    c.set_speed(100)
    ft.now += 1
    assert c.now() == pytest.approx(170)
    c.pause()
    ft.now += 10
    assert c.now() == pytest.approx(170)
    c.seek(900)
    c.play()
    ft.now += 10
    assert c.now() == 1000 and c.finished  # clamped at end
    c.seek(-5)
    assert c.now() == 0


def test_clock_rejects_bad_speed():
    with pytest.raises(ValueError):
        SimClock(speed=0)
    c = SimClock()
    with pytest.raises(ValueError):
        c.set_speed(10_000)

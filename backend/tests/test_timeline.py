import pytest

from app.sim.timeline import RaceTimeline

from .conftest import SC_WINDOW


@pytest.fixture(scope="module")
def tl(mini_race):
    return RaceTimeline(mini_race.laps, mini_race.results)


def test_cars_and_status(tl):
    assert set(tl.cars) == {"6", "7", "91"}
    assert tl.cars["6"].finished and tl.cars["7"].finished
    assert not tl.cars["91"].finished and tl.cars["91"].status == "Retired"


def test_flag_periods(tl):
    flags = [f for _, f in tl.flag_periods]
    assert flags[0] == "GF" and "SF" in flags and flags[-1] == "FF"
    mid = (SC_WINDOW[0] + SC_WINDOW[1]) / 2
    assert tl.flag_at(100) == "GF"
    assert tl.flag_at(mid) == "SF"
    assert tl.flag_at(tl.duration + 10) == "FF"


def test_car_state_running_and_pit(tl):
    car6 = tl.cars["6"].laps.set_index("lap")
    lap11_start = car6.loc[11, "start_s"]
    s = tl.car_state("6", lap11_start + 30)  # inside the 75s pit stop
    assert s["in_pit"] and s["status"] == "running"
    assert s["laps"] == 10 and s["pit_stops"] == 1
    s2 = tl.car_state("6", lap11_start + 100)
    assert not s2["in_pit"] and s2["stint_laps"] == 0
    s3 = tl.car_state("6", car6.loc[15, "elapsed_s"] + 1)
    assert s3["stint_laps"] == 5  # out-lap 11 + laps 12-15


def test_car_state_retired_and_finished(tl):
    assert tl.car_state("91", tl.duration)["status"] == "retired"
    assert tl.car_state("6", tl.duration + 1)["status"] == "finished"


def test_standings_order_and_gaps(tl):
    t = 1500
    st = tl.standings(t)
    assert [s["position"] for s in st] == [1, 2, 3]
    assert st[0]["laps"] >= st[1]["laps"]
    hyper = [s for s in st if s["class"] == "HYPERCAR"]
    assert [s["class_position"] for s in hyper] == [1, 2]
    assert hyper[0]["gap_to_class_leader"] is None
    gap = hyper[1]["gap_to_class_leader"]
    assert gap is not None and ("seconds" in gap or "laps" in gap)
    if "seconds" in gap:
        assert gap["seconds"] > 0
    gt = [s for s in st if s["class"] == "LMGT3"][0]
    assert gt["class_position"] == 1


def test_lapped_gap(tl):
    st = tl.standings(3000)
    gt = next(s for s in st if s["car"] == "91")
    assert gt["gap_to_leader"] == {"laps": pytest.approx(gt["gap_to_leader"]["laps"])}
    assert gt["gap_to_leader"]["laps"] >= 1


def test_standings_class_filter_and_frozen(tl):
    st = tl.standings(4000, cls="HYPERCAR")
    assert {s["car"] for s in st} == {"6", "7"}
    frozen = tl.standings(5000, frozen={"6": 1000})
    s6 = next(s for s in frozen if s["car"] == "6")
    assert s6["status"] == "retired"
    assert s6["laps"] == tl.car_state("6", 1000)["laps"]


def test_events(tl):
    ev = tl.events_between(0, tl.duration + 1)
    types = {e.type for e in ev}
    assert {"pit_in", "pit_out", "driver_change", "flag", "retired"} <= types
    assert all(a.t <= b.t for a, b in zip(ev, ev[1:], strict=False))
    car6_pits = [e for e in ev if e.car == "6" and e.type == "pit_in"]
    assert [e.data["lap"] for e in car6_pits] == [10, 20]
    # window semantics (t0, t1]
    first = ev[0]
    assert first not in tl.events_between(first.t, first.t + 0.001)
    assert first in tl.events_between(first.t - 0.001, first.t)
    only6 = tl.events_between(0, tl.duration + 1, car="6")
    assert all(e.car in (None, "6") for e in only6)


def test_retired_cars_have_no_time_gaps(tl):
    st = tl.standings(tl.duration)
    gt = next(s for s in st if s["car"] == "91")
    assert gt["status"] == "retired"
    assert gt["gap_to_leader"] is None and gt["interval"] is None
    assert gt["gap_to_class_leader"] is None
    for s in st:
        for k in ("gap_to_leader", "gap_to_class_leader", "interval"):
            g = s[k]
            assert g is None or g.get("laps", 1) >= 1 and g.get("seconds", 0) >= 0

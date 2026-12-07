import math

import numpy as np
import pytest

from app.data.track_geometry import build_from_relation, chain_ways, orient_loop
from app.sim import track as track_mod
from app.sim.track import (
    build_track,
    curvature,
    gear_for_speed,
    physics_speed_profile,
    rpm_for,
)


@pytest.fixture(scope="module")
def track():
    return build_track("le-mans")


def test_profile_shape(track):
    assert track.length_m == pytest.approx(13626)
    assert track.dist[0] == 0 and track.dist[-1] == pytest.approx(track.length_m)
    assert np.all(np.diff(track.cum_time) > 0)
    assert 185 < track.ref_lap_time < 260
    assert 320 < track.speed_kph.max() <= 345 and track.speed_kph.min() > 60


def test_real_geometry_loaded(track):
    assert track.x is not None and track.geometry_source.startswith("OpenStreetMap")
    assert "ODbL" in track.geometry_source
    # closed loop: start and end coincide
    assert track.xy_at(0) == pytest.approx(track.xy_at(track.length_m), abs=1e-6)
    # the circuit spans several km (Mulsanne straight)
    assert np.ptp(track.y) > 4000
    names = {lb["name"] for lb in track.labels}
    assert {"Virage de Mulsanne", "Virage d'Arnage", "Tertre Rouge"} <= names
    assert len(track.pit_lane) >= 1


def test_sectors(track):
    b1, b2 = track.sector_bounds_m
    assert 0 < b1 < b2 < track.length_m
    s = track.sector_ref_times()
    assert sum(s) == pytest.approx(track.ref_lap_time)
    assert track.sector_of(10) == 1
    assert track.sector_of(b1 + 1) == 2 and track.sector_of(b2 + 1) == 3


@pytest.mark.parametrize(
    "corner",
    [
        "Chicane Dunlop",
        "Chicane Daytona",
        "Chicane Michelin",
        "Virage de Mulsanne",
        "Virage d'Indianapolis",
        "Virage d'Arnage",
        "Chicane Ford",
    ],
)
def test_braking_zone_before_each_major_corner(track, corner):
    d = next(lb["dist_m"] for lb in track.labels if lb["name"] == corner)
    zones = [z for z, _ in track.braking_zones]
    assert any(0 <= d - z < 350 for z in zones), (corner, d)
    # and the car is slow there
    assert track.sample(d)["speed_kph"] < 200


def test_mulsanne_straight_is_flat_out(track):
    d = next(lb["dist_m"] for lb in track.labels if lb["name"] == "Chicane Daytona")
    s = track.sample(d - 500)
    assert s["speed_kph"] > 300 and s["throttle"] == 1.0


def test_throttle_brake_exclusive(track):
    assert np.all((track.throttle == 0) | (track.brake == 0))
    assert track.throttle.max() == 1.0 and track.brake.max() > 0.3


def test_fallback_without_geometry(monkeypatch, tmp_path):
    monkeypatch.setattr(track_mod, "GEOMETRY_DIR", tmp_path)
    t = build_track("le-mans")
    assert t.x is None and t.xy_at(100) is None and t.labels == []
    assert 200 < t.ref_lap_time < 260


def test_curvature_of_circle():
    r = 200.0
    a = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    k = curvature(r * np.cos(a), r * np.sin(a))
    assert np.allclose(k, 1 / r, rtol=1e-3)


def test_physics_profile_limits():
    v_straight = physics_speed_profile(np.zeros(2000), 5.0)
    assert np.allclose(v_straight, 95.0)
    kappa = np.zeros(2000)
    kappa[1000:1010] = 1 / 30.0  # hairpin
    v = physics_speed_profile(kappa, 5.0)
    assert v[1005] < 25 and v[0] == pytest.approx(95.0)
    # braking before the hairpin is gradual, not instantaneous
    assert v[990] > v[1000] and v[950] > v[990]


def test_gear_and_rpm():
    assert gear_for_speed(0) == 0
    assert gear_for_speed(80) == 1
    assert gear_for_speed(330) == 7
    gears = [gear_for_speed(v) for v in range(10, 340, 10)]
    assert gears == sorted(gears)
    assert 4000 <= rpm_for(200, gear_for_speed(200)) <= 9000


# ---------------------------------------------------------------- OSM builder


def _square(n=10, size=0.01):
    """Four ways forming a closed square (lat, lon), deliberately unordered/reversed."""
    c = [(0, 0), (0, size), (size, size), (size, 0)]
    ways = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        ways.append(
            [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
        )
    return [ways[0], list(reversed(ways[2])), ways[1], list(reversed(ways[3]))]


def test_chain_ways_closes_loop():
    loop = chain_ways(_square())
    assert loop[0] == loop[-1]
    assert len(loop) == 41


def test_chain_ways_detects_gap():
    ways = _square()
    ways[1] = [(p[0] + 0.5, p[1]) for p in ways[1]]
    with pytest.raises(ValueError):
        chain_ways(ways)


def test_orient_loop_start_and_direction():
    loop = chain_ways(_square())
    start = (0.0, 0.005)
    fwd = orient_loop(loop, start, direction_hint=(0.0, 0.008))
    assert fwd[0] == pytest.approx(start)
    # next points move towards the hint (increasing lon)
    assert fwd[3][1] > fwd[0][1]
    rev = orient_loop(loop, start, direction_hint=(0.0, 0.002))
    assert rev[3][1] < rev[0][1]


def test_build_from_relation():
    ways = _square()
    rel = {
        "id": 1,
        "members": [
            {
                "type": "way",
                "role": "",
                "geometry": [{"lat": a, "lon": b} for a, b in w],
                "tags": {"name": f"W{i}"},
            }
            for i, w in enumerate(ways)
        ]
        + [{"type": "node", "role": "start-finish", "lat": 0.0, "lon": 0.005}],
    }
    out = build_from_relation(rel, direction_hint=(0.0, 0.008))
    side = 0.01 * 111_320
    assert out["osm_length_m"] == pytest.approx(4 * side, rel=0.01)
    assert out["centerline"][0] == out["centerline"][-1]
    assert {lb["name"] for lb in out["labels"]} == {"W0", "W1", "W2", "W3"}
    assert all(0 <= lb["dist_m"] <= out["osm_length_m"] for lb in out["labels"])
    assert math.isclose(out["origin"]["lat"], 0.005, abs_tol=0.002)

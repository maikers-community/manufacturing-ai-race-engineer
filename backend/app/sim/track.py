"""Track model: a reference speed profile used to place the car on track within a lap.

The profile for Circuit de la Sarthe is an approximation built from publicly known corner
and straight speeds of a Hypercar (~3:27-3:30 lap). Real lap and sector times from timing
data are used to *time-warp* this profile, so the car's position and speed are consistent
with what actually happened on each lap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# (distance from the timing line in metres, target speed in km/h)
LE_MANS_KEYPOINTS: list[tuple[float, float]] = [
    (0, 255),
    (550, 292),
    (700, 215),
    (820, 180),  # pit straight -> Dunlop curve
    (1000, 135),
    (1120, 150),
    (1550, 255),
    (1800, 205),  # Dunlop chicane -> Esses
    (2050, 185),
    (2350, 130),
    (2500, 160),  # Esses -> Tertre Rouge
    (3800, 330),
    (4850, 338),
    (5000, 150),
    (5150, 140),  # Mulsanne -> chicane 1
    (5350, 195),
    (6300, 336),
    (6450, 150),
    (6620, 150),  # -> chicane 2
    (6800, 205),
    (8000, 337),
    (8200, 105),
    (8350, 100),  # -> Mulsanne corner
    (8600, 185),
    (9900, 322),
    (10200, 312),
    (10550, 275),  # -> Mulsanne kink
    (10700, 135),
    (10850, 115),
    (11050, 85),
    (11150, 90),  # Indianapolis -> Arnage
    (11700, 285),
    (11950, 230),
    (12350, 215),
    (12700, 225),  # Porsche curves
    (13050, 245),
    (13200, 115),
    (13330, 105),
    (13450, 175),  # Ford chicanes
    (13626, 255),
]

TRACKS = {
    "le-mans": {
        "name": "Circuit de la Sarthe",
        "length_m": 13626.0,
        "keypoints": LE_MANS_KEYPOINTS,
        # Typical green-flag share of lap time per sector (from 2024 race timing).
        "sector_time_shares": (0.154, 0.390),
        "pit_speed_limit_kph": 60.0,
    }
}

GEAR_TOP_SPEEDS_KPH = np.array([95, 135, 170, 205, 245, 285, 345], dtype=float)
MAX_RPM = 9000.0
MIN_RPM = 4200.0


@dataclass
class TrackProfile:
    track_id: str
    name: str
    length_m: float
    dist: np.ndarray  # sample distances (m)
    speed_kph: np.ndarray  # reference speed at each sample
    cum_time: np.ndarray  # reference time from line to each sample (s)
    throttle: np.ndarray  # 0..1
    brake: np.ndarray  # 0..1 (relative brake pressure)
    throttle_smooth: np.ndarray  # throttle low-pass along the lap (thermal load proxy)
    sector_bounds_m: tuple[float, float]
    pit_speed_limit_kph: float
    braking_zones: list[tuple[float, float]] = field(default_factory=list)  # (dist, intensity)
    x: np.ndarray | None = None  # centre-line coordinates (m) at each sample, if geometry known
    y: np.ndarray | None = None
    labels: list[dict] = field(default_factory=list)  # named corners {name, dist_m}
    pit_lane: list[list[list[float]]] = field(default_factory=list)
    geometry_source: str | None = None

    @property
    def ref_lap_time(self) -> float:
        return float(self.cum_time[-1])

    def sector_of(self, d: float) -> int:
        b1, b2 = self.sector_bounds_m
        return 1 if d < b1 else (2 if d < b2 else 3)

    def sector_ref_times(self) -> tuple[float, float, float]:
        b1, b2 = self.sector_bounds_m
        t1 = float(np.interp(b1, self.dist, self.cum_time))
        t2 = float(np.interp(b2, self.dist, self.cum_time))
        return t1, t2 - t1, self.ref_lap_time - t2

    def dist_at_ref_time(self, t: float) -> float:
        return float(np.interp(t, self.cum_time, self.dist))

    def xy_at(self, d: float) -> tuple[float, float] | None:
        if self.x is None or self.y is None:
            return None
        d = float(d) % self.length_m
        return float(np.interp(d, self.dist, self.x)), float(np.interp(d, self.dist, self.y))

    def sample(self, d: float) -> dict[str, float]:
        d = float(np.clip(d, 0.0, self.length_m))
        return {
            "speed_kph": float(np.interp(d, self.dist, self.speed_kph)),
            "throttle": float(np.interp(d, self.dist, self.throttle)),
            "brake": float(np.interp(d, self.dist, self.brake)),
            "throttle_smooth": float(np.interp(d, self.dist, self.throttle_smooth)),
        }


def gear_for_speed(speed_kph: float) -> int:
    if speed_kph < 2:
        return 0
    idx = int(np.searchsorted(GEAR_TOP_SPEEDS_KPH, speed_kph * 1.04))
    return min(idx + 1, len(GEAR_TOP_SPEEDS_KPH))


def rpm_for(speed_kph: float, gear: int) -> float:
    if gear <= 0:
        return 1800.0
    top = GEAR_TOP_SPEEDS_KPH[gear - 1]
    return float(np.clip(speed_kph / top * MAX_RPM, MIN_RPM if speed_kph > 5 else 1800, MAX_RPM))


GEOMETRY_DIR = Path(__file__).resolve().parent.parent / "tracks"
G = 9.81


def load_geometry(track_id: str) -> dict | None:
    path = GEOMETRY_DIR / f"{track_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _gauss_smooth_wrap(a: np.ndarray, sigma: float) -> np.ndarray:
    w = max(int(3 * sigma), 1)
    k = np.exp(-0.5 * (np.arange(-w, w + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.concatenate([a[-w:], a, a[:w]]), k, mode="valid")


def curvature(x: np.ndarray, y: np.ndarray, h: int = 4) -> np.ndarray:
    """Curvature (1/m) of a closed, evenly sampled polyline via circumscribed circles."""
    p0 = np.stack([np.roll(x, h), np.roll(y, h)], 1)
    p1 = np.stack([x, y], 1)
    p2 = np.stack([np.roll(x, -h), np.roll(y, -h)], 1)
    a = np.linalg.norm(p1 - p0, axis=1)
    b = np.linalg.norm(p2 - p1, axis=1)
    c = np.linalg.norm(p2 - p0, axis=1)
    cross = np.abs((p1 - p0)[:, 0] * (p2 - p0)[:, 1] - (p1 - p0)[:, 1] * (p2 - p0)[:, 0])
    return 2 * cross / np.maximum(a * b * c, 1e-9)


def physics_speed_profile(kappa: np.ndarray, step: float, vmax_ms: float = 95.0) -> np.ndarray:
    """Quasi-steady-state lap simulation for a Hypercar-like car.

    Cornering: v^2 * kappa <= g * (1.5 + 2.0 * (v / 83)^2)   (mechanical grip + downforce)
    Accel:     min(9, P/m / v) - drag                          (~520 kW, ~1030 kg)
    Braking:   14 + 0.0025 v^2 m/s^2                           (aero-assisted, ~3.5 g at 300)
    """
    den = kappa - 2.0 * G / 83.0**2
    v = np.where(den > 0, np.sqrt(1.5 * G / np.maximum(den, 1e-12)), vmax_ms)
    v = np.minimum(v, vmax_ms)
    n = len(v)
    for _ in range(2):  # two laps so the wrap-around converges
        for i in range(1, 2 * n):
            j, k = i % n, (i - 1) % n
            acc = min(9.0, 520.0 / max(v[k], 1.0)) - 0.00035 * v[k] ** 2
            v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * max(acc, 0.0) * step))
        for i in range(2 * n - 1, 0, -1):
            j, k = (i - 1) % n, i % n
            dec = 14.0 + 0.0025 * v[k] ** 2
            v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * dec * step))
    return v


def build_track(track_id: str = "le-mans", step_m: float = 10.0) -> TrackProfile:
    spec = TRACKS[track_id]
    length = float(spec["length_m"])
    dist = np.arange(0.0, length + step_m / 2, step_m)
    dist[-1] = length
    geo = load_geometry(track_id)
    x = y = None
    labels: list[dict] = []
    pit_lane: list = []
    source = None

    if geo is not None:
        c = np.asarray(geo["centerline"], dtype=float)
        seg = np.hypot(*np.diff(c, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        scale = length / cum[-1]  # match the official length exactly
        cum *= scale
        fine = 5.0
        s_f = np.arange(0.0, length, fine)
        xf = _gauss_smooth_wrap(np.interp(s_f, cum, c[:, 0]), 4)
        yf = _gauss_smooth_wrap(np.interp(s_f, cum, c[:, 1]), 4)
        kappa = _gauss_smooth_wrap(curvature(xf, yf), 2)
        v = physics_speed_profile(kappa, fine)
        s_wrap = np.append(s_f, length)
        speed = np.interp(dist, s_wrap, np.append(v, v[0])) * 3.6
        x = np.interp(dist, cum, c[:, 0])
        y = np.interp(dist, cum, c[:, 1])
        labels = [
            {"name": lb["name"], "dist_m": round(lb["dist_m"] * scale, 1)}
            for lb in geo.get("labels", [])
        ]
        pit_lane = geo.get("pit_lane", [])
        source = f"{geo.get('source')} - {geo.get('attribution')}"
    else:
        kp = np.array(spec["keypoints"], dtype=float)
        speed = np.interp(dist, kp[:, 0], kp[:, 1])
        kernel = np.ones(5) / 5
        speed = np.convolve(np.pad(speed, 2, mode="wrap"), kernel, mode="valid")
    speed_ms = speed / 3.6

    dt = np.diff(dist) / ((speed_ms[1:] + speed_ms[:-1]) / 2)
    cum_time = np.concatenate([[0.0], np.cumsum(dt)])

    dv = np.gradient(speed, dist)  # km/h per metre
    throttle = np.clip(0.55 + dv * 6.0, 0.0, 1.0)
    throttle[dv > 0.02] = 1.0
    throttle[(speed > 300) & (dv >= -0.01)] = 1.0
    brake = np.clip(-dv * 1.1, 0.0, 1.0)
    brake[brake < 0.05] = 0.0
    throttle[brake > 0] = 0.0

    # Exponential moving average of throttle along distance (thermal load proxy), wrap-aware.
    alpha = step_m / 1500.0
    sm = np.empty_like(throttle)
    acc = float(throttle.mean())
    for _ in range(2):  # two passes so the start of the lap is "warmed up"
        for i, v_ in enumerate(throttle):
            acc += alpha * (v_ - acc)
            sm[i] = acc

    # Braking zones: local maxima of brake intensity.
    zones: list[tuple[float, float]] = []
    in_zone, peak, peak_d = False, 0.0, 0.0
    for d_i, b in zip(dist, brake, strict=True):
        if b > 0 and not in_zone:
            in_zone, peak, peak_d = True, b, d_i
        elif b > 0:
            if b > peak:
                peak, peak_d = b, d_i
        elif in_zone:
            zones.append((float(peak_d), float(peak)))
            in_zone = False

    sh1, sh2 = spec["sector_time_shares"]
    total = cum_time[-1]
    b1 = float(np.interp(sh1 * total, cum_time, dist))
    b2 = float(np.interp((sh1 + sh2) * total, cum_time, dist))

    return TrackProfile(
        track_id=track_id,
        name=spec["name"],
        length_m=length,
        dist=dist,
        speed_kph=speed,
        cum_time=cum_time,
        throttle=throttle,
        brake=brake,
        throttle_smooth=sm,
        sector_bounds_m=(b1, b2),
        pit_speed_limit_kph=float(spec["pit_speed_limit_kph"]),
        braking_zones=zones,
        x=x,
        y=y,
        labels=labels,
        pit_lane=pit_lane,
        geometry_source=source,
    )

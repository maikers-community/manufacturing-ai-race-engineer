"""Strategy priors learned from a *historical* race (Le Mans 2023).

Everything the strategy engine knows before the current race starts comes from here:
pit-stop time loss under green / safety car / FCY, stint lengths, how often safety cars
and FCYs happen and how long they last, how teams react to them, and how lap times evolve
through a stint. During the race the online models blend these priors with what has
been observed so far.

    uv run python -m app.strategy.priors     # writes app/strategy/priors.json (~2 s)
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.sim.car_model import TYRE_MAX_AGE_LAPS
from app.sim.timeline import RaceTimeline
from app.strategy import measure as M

PRIORS_PATH = Path(__file__).with_name("priors.json")
PRIORS_VERSION = 1
TRAIN_DATASET = "wec-2023-le-mans-race"
STRATEGY_CLASS = "HYPERCAR"
OPP_BINS = [0.0, 0.25, 0.5, 0.75]  # stint-fraction bins for opportunistic stops

# Stated assumptions (no labelled data exists for these; shown in the UI).
ASSUMPTIONS = {
    "rain_slick_penalty": 0.18,  # lap time +18% on slicks in the rain
    "rain_wet_penalty": 0.07,  # +7% on wets in the rain (the rain itself slows everyone)
    "dry_wet_penalty": 0.05,  # +5% on wets on a dry track
    "weather_pit_prob": 0.7,  # chance per lap that a car on the wrong tyre pits
    "rain_climatology_frac": 0.08,  # long-range rain chance when the forecast has no skill
    "rain_mean_shower_s": 2400.0,
    "fuel_reserve_pct": 1.0,
}


def _fuel_and_tyre_effect(tl: RaceTimeline, cls: str) -> tuple[float, float, float]:
    """Lap time change per lap of stint (fuel burn) and per lap of tyre age, with car and
    hour-of-race fixed effects (track evolution / night)."""
    rows = []
    for car, ct in tl.cars.items():
        if ct.cls != cls:
            continue
        g = ct.laps.reset_index(drop=True)
        pit = g["pit_time_s"].to_numpy(float)
        sl = np.zeros(len(g))
        ta = np.zeros(len(g))
        k, age = 0, 0.0
        for i in range(len(g)):
            if pit[i] > 0:
                k = 0
                if pit[i] >= M.TYRE_CHANGE_PIT_S or age >= TYRE_MAX_AGE_LAPS:
                    age = 0.0
            sl[i], ta[i] = k, age
            k += 1
            age += 1
        rows.append(g.assign(sl=sl, ta=ta, car=car))
    d = pd.concat(rows)
    m = (d["flag"] == "GF") & (d["pit_time_s"] == 0) & (~d["in_pit_at_line"]) & (d["sl"] >= 1)
    d = d[m]
    d = d[d["lap_time_s"] < d.groupby("car")["lap_time_s"].transform("median") * 1.07]
    cars = pd.get_dummies(d["car"]).to_numpy(float)
    hours = pd.get_dummies((d["start_s"] // 3600).astype(int)).to_numpy(float)[:, 1:]
    x = np.column_stack([cars, hours, d["sl"], d["ta"]])
    y = d["lap_time_s"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return float(beta[-2]), float(beta[-1]), float(np.std(resid))


def _flag_lap_factor(tl: RaceTimeline, cls: str, green_lap: float, flag: str) -> float:
    """Speed relative to green (green lap / median lap time) for laps run under `flag`."""
    lts = []
    for ct in tl.cars.values():
        if ct.cls != cls:
            continue
        g = ct.laps
        m = (g["flag"] == flag) & (g["pit_time_s"] == 0) & (~g["in_pit_at_line"])
        lts.extend(g.loc[m, "lap_time_s"].tolist())
    return float(np.clip(green_lap / np.median(lts), 0.2, 1.0)) if lts else 0.5


def _refuel_rate(tl: RaceTimeline, cls: str) -> tuple[float, float]:
    """Pit-lane time vs energy put back in (fuel-only green stops): seconds per green lap of
    energy, and the typical refill. A top-up is quicker than a full tank."""
    x, y = [], []
    for ct in tl.cars.values():
        if ct.cls != cls:
            continue
        gl = M.car_green_lap(ct)
        if not np.isfinite(gl):
            continue
        e = M.energy_laps(ct, gl)
        pit = ct.laps["pit_time_s"].to_numpy(float)
        for a, b, ended in M.stint_bounds(ct, len(pit)):
            if ended and b + 1 < len(pit) and 30 < pit[b + 1] < M.TYRE_CHANGE_PIT_S:
                x.append(float(e[a : b + 1].sum()))
                y.append(float(pit[b + 1]))
    x, y = np.asarray(x), np.asarray(y)
    slope = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), y, rcond=None)[0][1]
    return float(max(slope, 0.0)), float(np.median(x))


def opportunistic_table(rows: list[dict], kind: str) -> list[float]:
    """P(pit during a neutralisation | stint fraction bin), Laplace-smoothed."""
    edges = OPP_BINS + [np.inf]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = [r["pitted"] for r in rows if r["kind"] == kind and lo <= r["stint_frac"] < hi]
        out.append(round((sum(sel) + 0.5) / (len(sel) + 1.0), 3))
    return out


def learn(tl: RaceTimeline, dataset_id: str, cls: str = STRATEGY_CLASS) -> dict:
    green_lap = M.class_green_lap(tl, cls)
    fuel, tyre, noise = _fuel_and_tyre_effect(tl, cls)

    stops = M.pit_stops(tl, cls)
    sane = [s for s in stops if -0.3 < s.lost_laps < 1.5]
    green = [s for s in sane if s.kind == "green" and s.clean]
    fuel_only = [s.lost_laps for s in green if not s.tyres]
    with_tyres = [s.lost_laps for s in green if s.tyres]
    tyre_extra_s = max((np.median(with_tyres) - np.median(fuel_only)) * green_lap, 0.0)

    stints = M.natural_stints(tl, cls)
    budgets = [s.energy_laps for s in stints]
    budget = float(np.median(budgets))

    refuel, refill = _refuel_rate(tl, cls)
    neutral = M.neutralisations(tl)
    behaviour = M.neutral_pit_behaviour(tl, cls, budget)
    green_h = M.green_seconds(tl, tl.duration) / 3600.0

    return {
        "version": PRIORS_VERSION,
        "trained_on": dataset_id,
        "class": cls,
        "created": time.strftime("%Y-%m-%d"),
        "green_lap_s": round(green_lap, 3),
        "fuel_effect_s_per_lap": round(fuel, 4),
        "tyre_age_s_per_lap": round(tyre, 4),
        "lap_noise_sd_s": round(noise, 3),
        "speed_factor": {
            "SC": round(_flag_lap_factor(tl, cls, green_lap, "SF"), 3),
            "FCY": round(_flag_lap_factor(tl, cls, green_lap, "FCY"), 3),
        },
        "pit": {
            "lane_fuel_s": round(float(np.median([s.pit_s for s in green if not s.tyres])), 1),
            "lane_tyres_s": round(float(np.median([s.pit_s for s in green if s.tyres])), 1),
            "tyre_extra_s": round(float(tyre_extra_s), 1),
            "refuel_s_per_energy_lap": round(refuel, 3),
            "typical_refill_energy_laps": round(refill, 2),
            # pit loss in laps of progress (x green lap = seconds); fuel-only stops for green
            "loss_laps": {
                "green": [round(x, 4) for x in sorted(fuel_only)],
                "SC": [round(s.lost_laps, 4) for s in sane if s.kind == "SC"],
                "FCY": [round(s.lost_laps, 4) for s in sane if s.kind == "FCY"],
            },
        },
        "stint_energy_laps": [round(x, 3) for x in sorted(budgets)],
        "stint_laps": sorted(int(s.laps) for s in stints),
        "neutral": {
            "green_hours": round(green_h, 3),
            "SC": {
                "count": sum(n["kind"] == "SC" for n in neutral),
                "durations_s": [round(n["duration_s"], 1) for n in neutral if n["kind"] == "SC"],
            },
            "FCY": {
                "count": sum(n["kind"] == "FCY" for n in neutral),
                "durations_s": [round(n["duration_s"], 1) for n in neutral if n["kind"] == "FCY"],
            },
        },
        "opportunistic_pit": {
            "bins": OPP_BINS,
            "SC": opportunistic_table(behaviour, "SC"),
            "FCY": opportunistic_table(behaviour, "FCY"),
        },
        "assumptions": dict(ASSUMPTIONS),
    }


@lru_cache(maxsize=1)
def get_priors(path: Path = PRIORS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: uv run python -m app.strategy.priors")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    from app.config import get_settings
    from app.sim.engine import _cached_timeline

    tl = _cached_timeline(TRAIN_DATASET, str(get_settings().raw_dir))
    priors = learn(tl, TRAIN_DATASET)
    PRIORS_PATH.write_text(json.dumps(priors, indent=1), encoding="utf-8")
    pit = priors["pit"]
    gl = priors["green_lap_s"]
    print(f"Strategy priors learned from {TRAIN_DATASET} ({priors['class']}) -> {PRIORS_PATH}")
    print(
        f"  green lap {gl:.1f}s, fuel effect {priors['fuel_effect_s_per_lap']:+.3f}s/lap, "
        f"tyre age {priors['tyre_age_s_per_lap']:+.3f}s/lap, noise {priors['lap_noise_sd_s']}s"
    )
    for k, v in pit["loss_laps"].items():
        print(
            f"  pit loss {k:5s}: n={len(v):3d} median {np.median(v) * gl:5.1f}s "
            f"(q25 {np.quantile(v, 0.25) * gl:5.1f}, q75 {np.quantile(v, 0.75) * gl:5.1f})"
        )
    print(
        f"  refuel {pit['refuel_s_per_energy_lap']}s per green lap of energy "
        f"(typical refill {pit['typical_refill_energy_laps']})"
    )
    print(
        f"  tyre change adds {pit['tyre_extra_s']}s; lane fuel {pit['lane_fuel_s']}s "
        f"tyres {pit['lane_tyres_s']}s"
    )
    b = priors["stint_energy_laps"]
    print(
        f"  natural stints n={len(b)} energy-laps median {np.median(b):.2f} "
        f"(q10 {np.quantile(b, 0.1):.2f}, q90 {np.quantile(b, 0.9):.2f}); "
        f"laps median {np.median(priors['stint_laps'])}"
    )
    n = priors["neutral"]
    print(
        f"  neutralisations: SC {n['SC']['count']} FCY {n['FCY']['count']} in "
        f"{n['green_hours']:.1f} green hours; speed factor {priors['speed_factor']}"
    )
    print(f"  opportunistic pit P by stint fraction {OPP_BINS}: {priors['opportunistic_pit']}")


if __name__ == "__main__":
    main()

"""Back-test of the strategy engine on the real Le Mans 2024 race (priors from 2023 only).

    uv run python -m app.strategy.evaluate            # full report (~1-2 min)
    uv run python -m app.strategy.evaluate --quick    # fewer decision points

1. Rival pit prediction: at every 10 minutes, the predicted next pit lap of every running
   Hypercar vs the lap it really pitted (and a naive "last stop + typical stint" baseline).
2. Safety car / FCY rate: expected number of neutralisations vs what happened.
3. Pit loss: what 2023 taught us vs what 2024 stops really cost.
4. Rain forecast feed: Brier score of "rain within the next hour" vs simple baselines.
5. Decisions vs the real teams: at every safety car / FCY and at regular green-flag
   moments, would the engine box this lap, and did the real team? Our car's energy is
   estimated from timing here (the synthetic energy sensor is scaled to the real stints
   and would leak the team's decision).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from app.config import get_settings
from app.sim.engine import RaceSimulator, _cached_race, _cached_timeline
from app.sim.scenario import Scenario
from app.sim.weather import WeatherModel
from app.strategy import measure as M
from app.strategy.engine import StrategyEngine
from app.strategy.field import FieldModel, actual_next_pit_lap
from app.strategy.hazard import NeutralisationModel
from app.strategy.priors import STRATEGY_CLASS, get_priors
from app.strategy.rain import RainForecast

TEST_DATASET = "wec-2024-le-mans-race"
GREEN_DECISION_TIMES_H = (1.5, 4.5, 8.5, 14.5, 20.5)


def eval_pit_prediction(tl, priors, weather, cls=STRATEGY_CLASS, step_s=600.0) -> dict:
    fm = FieldModel(tl, priors, weather, cls)
    neutral = M.neutralisations(tl)
    naive_laps = int(np.median(priors["stint_laps"]))
    rows = []
    for t in np.arange(1800.0, tl.duration - 3600.0, step_s):
        for c in fm.snapshot(t):
            if c.status != "running" or c.in_pit:
                continue
            actual = actual_next_pit_lap(tl, c.car, t)
            if actual is None:
                continue
            ct = tl.cars[c.car]
            t_act = float(ct.end[np.flatnonzero(ct.laps["lap"].to_numpy() == actual)[0]])
            green = not any(n["start"] < t_act + 60 and (n["end"] or np.inf) > t for n in neutral)
            rows.append(
                (
                    c.next_pit_lap - actual,
                    c.laps - c.stint_laps + naive_laps - actual,
                    c.next_pit_lap_lo <= actual <= c.next_pit_lap_hi,
                    green,
                )
            )
    err = np.array([r[0] for r in rows])
    naive = np.array([r[1] for r in rows])
    cover = np.array([r[2] for r in rows])
    green = np.array([r[3] for r in rows])

    def stats(m):
        return {
            "n": int(m.sum()),
            "mae_laps": round(float(np.abs(err[m]).mean()), 2),
            "within_1_lap": round(float((np.abs(err[m]) <= 1).mean()), 3),
            "range_coverage": round(float(cover[m].mean()), 3),
            "naive_mae_laps": round(float(np.abs(naive[m]).mean()), 2),
            "naive_within_1_lap": round(float((np.abs(naive[m]) <= 1).mean()), 3),
        }

    return {"all": stats(np.ones_like(green)), "green_until_stop": stats(green)}


def eval_hazard(tl, priors) -> dict:
    model = NeutralisationModel(priors, tl)
    events = M.neutralisations(tl)
    nz = priors["neutral"]
    prior_rate = (nz["SC"]["count"] + nz["FCY"]["count"]) / nz["green_hours"]
    green_h = M.green_seconds(tl, tl.duration) / 3600.0
    # 30-minute windows: predicted P(a neutralisation starts) vs whether one did
    brier, brier_base, p_sum = [], [], 0.0
    starts = np.array([e["start"] for e in events])
    for t in np.arange(0.0, tl.duration - 1800.0, 1800.0):
        st = model.state(t)
        if st["current"]:
            continue
        p = st["prob_within"]["1800"]["any"]
        hit = float(((starts > t) & (starts <= t + 1800)).any())
        p_sum += p
        brier.append((p - hit) ** 2)
        base = 1 - np.exp(-prior_rate * 0.5)
        brier_base.append((base - hit) ** 2)
    return {
        "observed": {k: sum(e["kind"] == k for e in events) for k in ("SC", "FCY")},
        "expected_from_2023_rate": round(prior_rate * green_h, 1),
        "green_hours": round(green_h, 1),
        "windows_30min": len(brier),
        "expected_windows_with_start": round(p_sum, 1),
        "brier": round(float(np.mean(brier)), 4),
        "brier_prior_only": round(float(np.mean(brier_base)), 4),
    }


def eval_pit_loss(tl, priors, cls=STRATEGY_CLASS) -> dict:
    gl = priors["green_lap_s"]
    stops = [s for s in M.pit_stops(tl, cls) if -0.3 < s.lost_laps < 1.5]
    out = {}
    for kind in ("green", "SC", "FCY"):
        prior = np.asarray(priors["pit"]["loss_laps"][kind]) * gl
        obs = np.asarray(
            [
                s.lost_laps
                for s in stops
                if s.kind == kind and (kind != "green" or (s.clean and not s.tyres))
            ]
        ) * M.class_green_lap(tl, cls)
        out[kind] = {
            "prior_n": len(prior),
            "prior_median_s": round(float(np.median(prior)), 1),
            "prior_mean_s": round(float(np.mean(prior)), 1),
            "test_n": len(obs),
            "test_median_s": round(float(np.median(obs)), 1) if len(obs) else None,
            "test_mean_s": round(float(np.mean(obs)), 1) if len(obs) else None,
        }
    return out


def eval_rain(weather: WeatherModel, priors, duration: float, seed: int = 7) -> dict:
    fc = RainForecast(weather, priors, seed=seed)
    clim = float(priors["assumptions"]["rain_climatology_frac"])
    rows = []
    for t in np.arange(0.0, duration - 3600.0, 600.0):
        p = fc.summary(t)["p_rain_within"]["3600"]
        future = np.arange(t + 60, t + 3601, 60.0)
        hit = float(any(fc.raining(x) for x in future))
        rows.append((p, hit, float(fc.raining(t))))
    p, hit, now = (np.array(x) for x in zip(*rows, strict=True))
    return {
        "issues": len(rows),
        "hours_with_rain_next_hour": round(float(hit.mean()), 3),
        "brier_forecast": round(float(np.mean((p - hit) ** 2)), 4),
        "brier_climatology": round(float(np.mean((clim - hit) ** 2)), 4),
        "brier_persistence": round(float(np.mean((now - hit) ** 2)), 4),
    }


def _decision_points(sim: RaceSimulator) -> list[tuple[float, str]]:
    tl = sim.timeline
    pts = [(n["start"] + 45.0, n["kind"]) for n in M.neutralisations(tl)]
    pts += [(h * 3600.0, "green") for h in GREEN_DECISION_TIMES_H if tl.flag_at(h * 3600) == "GF"]
    return sorted(pts)


def team_boxed(tl, car: str, t: float) -> bool:
    """Did the real team bring the car in at the end of the lap in progress at t?"""
    n_done = tl.car_lap_index(car, t)
    in_line = tl.cars[car].laps["in_pit_at_line"].to_numpy(bool)
    return bool(n_done < len(in_line) and in_line[n_done])


def eval_decisions(cars: list[str] | None = None, samples: int = 120) -> dict:
    s = get_settings()
    tl = _cached_timeline(TEST_DATASET, str(s.raw_dir))
    if cars is None:
        cars = [c for c, ct in tl.cars.items() if ct.cls == STRATEGY_CLASS and len(ct.end) > 150]
    rows = []
    for car in cars:
        sc = Scenario(id=f"bt-{car}", name="backtest", dataset_id=TEST_DATASET, focus_car=car)
        sim = RaceSimulator(sc, raw_dir=s.raw_dir)
        eng = StrategyEngine(sim, samples=samples, energy_source="timing")
        for t, kind in _decision_points(sim):
            if t >= tl.cars[car].last_end:
                continue
            a = eng.assess(t)
            if a["recommendation"]["action"] == "NONE":
                continue  # in the pit lane / out of the race
            rows.append(
                {
                    "car": car,
                    "t": t,
                    "kind": kind,
                    "engine_box": a["recommendation"]["action"] == "BOX_NOW",
                    "team_box": team_boxed(tl, car, t),
                    "laps_left": a["focus"]["laps_left"],
                }
            )
    out = {"n": len(rows)}
    for name, sel in (
        ("all", rows),
        ("neutralised", [r for r in rows if r["kind"] != "green"]),
        ("green", [r for r in rows if r["kind"] == "green"]),
    ):
        if not sel:
            continue
        both = sum(r["engine_box"] and r["team_box"] for r in sel)
        eng_only = sum(r["engine_box"] and not r["team_box"] for r in sel)
        team_only = sum(r["team_box"] and not r["engine_box"] for r in sel)
        neither = len(sel) - both - eng_only - team_only
        out[name] = {
            "n": len(sel),
            "agreement": round((both + neither) / len(sel), 3),
            "both_box": both,
            "engine_box_team_stayed": eng_only,
            "team_box_engine_stayed": team_only,
            "both_stay": neither,
        }
    out["rows"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="decisions for 6 cars only")
    args = ap.parse_args()
    s = get_settings()
    priors = get_priors()
    race = _cached_race(TEST_DATASET, str(s.raw_dir))
    tl = _cached_timeline(TEST_DATASET, str(s.raw_dir))
    weather = WeatherModel(race.weather, race.race_start_utc)
    t0 = time.time()
    print(f"Strategy back-test on {TEST_DATASET} (priors from {priors['trained_on']})\n")

    pp = eval_pit_prediction(tl, priors, weather)
    print("1. Rival pit prediction (next pit lap, every 10 min, all running Hypercars)")
    for k, v in pp.items():
        print(
            f"   {k:17s} n={v['n']:4d}  MAE {v['mae_laps']:.2f} laps, within 1 lap "
            f"{v['within_1_lap']:.0%}, range covers {v['range_coverage']:.0%}   | naive: MAE "
            f"{v['naive_mae_laps']:.2f}, within 1 lap {v['naive_within_1_lap']:.0%}"
        )

    hz = eval_hazard(tl, priors)
    print("\n2. Safety car / FCY")
    print(
        f"   observed {hz['observed']}; expected from the 2023 rate: "
        f"{hz['expected_from_2023_rate']} in {hz['green_hours']} green hours"
    )
    print(
        f"   30-min windows: {hz['windows_30min']}, expected with a start "
        f"{hz['expected_windows_with_start']}; Brier {hz['brier']} (2023 rate only "
        f"{hz['brier_prior_only']})"
    )

    pl = eval_pit_loss(tl, priors)
    print("\n3. Pit loss (green-equivalent seconds): 2023 prior vs 2024 reality")
    for k, v in pl.items():
        print(
            f"   {k:5s} 2023 n={v['prior_n']:3d} median {v['prior_median_s']:5.1f} mean "
            f"{v['prior_mean_s']:5.1f} | 2024 n={v['test_n']:3d} median {v['test_median_s']} "
            f"mean {v['test_mean_s']}"
        )

    rn = eval_rain(weather, priors, tl.duration)
    print("\n4. Rain forecast feed: 'rain within the next hour', issued every 10 min")
    print(
        f"   {rn['issues']} forecasts; Brier forecast {rn['brier_forecast']} vs climatology "
        f"{rn['brier_climatology']} vs persistence {rn['brier_persistence']}"
    )

    cars = ["6", "7", "50", "51", "8", "12"] if args.quick else None
    dec = eval_decisions(cars)
    print("\n5. Box-this-lap decisions vs the real teams (our energy estimated from timing)")
    for k in ("all", "neutralised", "green"):
        if k not in dec:
            continue
        v = dec[k]
        print(
            f"   {k:12s} n={v['n']:3d} agreement {v['agreement']:.0%} (both box {v['both_box']}, "
            f"both stay {v['both_stay']}, engine-only box {v['engine_box_team_stayed']}, "
            f"team-only box {v['team_box_engine_stayed']})"
        )
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

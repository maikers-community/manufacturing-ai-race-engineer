"""Train the predictive-maintenance model on a *different* race than the one we replay.

    uv run python -m app.pm.train            # trains on Le Mans 2023, writes app/pm/model.json

Steps
1. Healthy runs: every 2023 Hypercar that did enough laps, simulated without faults.
   -> per-lap context + signals -> ridge regressions (healthy-behaviour model).
2. Alarm thresholds from *held-out* residuals (3-fold, split by car), so they reflect how
   the model behaves on cars it has not seen.
3. Fault runs: each fault type injected into random 2023 cars at random times and speeds.
   Their (known, training-only) severity gives each fault's signature and failure amplitude,
   and the fitted growth exponents give the prognosis prior.

The 2024 race (used by every scenario) is never touched here: it is the test set.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import numpy as np

from app.pm.features import CONTEXT, SIGNALS
from app.pm.model import (
    MODEL_PATH,
    HealthModel,
    Signature,
    fit_growth,
    fit_healthy,
    lap_load,
)
from app.pm.runs import RunData, RunSpec, build_car, cars_of_class, extract_run
from app.sim.faults import FAULT_TYPES

TRAIN_DATASET = "wec-2023-le-mans-race"
TRAIN_CLASS = "HYPERCAR"
MIN_LAPS = 150
FOLDS = 3
RUNS_PER_FAULT = 10
FAULT_TTF_RANGES = {
    "cooling_leak": (3600.0, 3 * 3600.0),
    "gearbox_bearing": (3 * 3600.0, 6 * 3600.0),
    "brake_disc_fr": (2 * 3600.0, 4 * 3600.0),
    "slow_puncture_rl": (900.0, 2700.0),
    "hybrid_battery_overheat": (3600.0, 3 * 3600.0),
    "sensor_drift_coolant": (1800.0, 2 * 3600.0),
}
SHAPE_GRID = np.arange(1.0, 3.51, 0.25)


def random_rain(rng: np.random.Generator, t0: float, t1: float) -> tuple:
    """0-3 synthetic rain windows (20 min - 2.5 h) inside [t0, t1] (data augmentation)."""
    out = []
    for _ in range(int(rng.choice([0, 1, 1, 2, 3]))):
        dur = float(rng.uniform(1200, 9000))
        start = float(rng.uniform(t0, max(t1 - dur, t0 + 1)))
        out.append((start, start + dur, float(rng.choice([1.0, 2.0, 3.0]))))
    return tuple(sorted(out))


def plan_runs(dataset_id: str, seed: int = 2023) -> tuple[list[RunSpec], list[RunSpec]]:
    rng = np.random.default_rng(seed)
    cars = cars_of_class(dataset_id, TRAIN_CLASS, MIN_LAPS)
    healthy = []
    for i, c in enumerate(cars):
        # every car twice: real (dry) weather and with synthetic rain
        healthy.append(RunSpec(dataset_id, c, seed=100 + i, faults=[]))
        rain = random_rain(rng, 1800, 22 * 3600) or ((8 * 3600, 10 * 3600, 2.0),)
        healthy.append(RunSpec(dataset_id, c, seed=300 + i, faults=[], rain=rain))
    faulty = []
    for k, ftype in enumerate(sorted(FAULT_TYPES)):
        lo, hi = FAULT_TTF_RANGES[ftype]
        for r in range(RUNS_PER_FAULT):
            car = cars[int(rng.integers(len(cars)))]
            end = build_car(dataset_id, car).end_time
            ttf = float(rng.uniform(lo, hi))
            onset = float(rng.uniform(2 * 3600, max(end - ttf - 1800, 2 * 3600 + 1)))
            faulty.append(
                RunSpec(
                    dataset_id,
                    car,
                    seed=500 + 50 * k + r,
                    faults=[(ftype, onset, ttf)],
                    t_from=onset - 3600,
                    t_to=onset + ttf + 1800,
                    rain=random_rain(rng, onset - 3600, onset + ttf),
                )
            )
    return healthy, faulty


def mewma_t2(model: HealthModel, run: RunData) -> np.ndarray:
    """Sequential MEWMA T^2 over a run's scored laps (as the live monitor computes it)."""
    e = np.zeros(len(model.signals))
    out = np.zeros(len(run.t_end))
    for i in range(len(run.t_end)):
        z = model.zscores(run.context[i], run.signals[i])
        e = model.ewma_lambda * z + (1 - model.ewma_lambda) * e
        out[i] = model.t2(e)
    return out


def _stack(runs: list[RunData]) -> tuple[np.ndarray, np.ndarray]:
    return np.vstack([r.context for r in runs]), np.vstack([r.signals for r in runs])


def calibrate_thresholds(runs: list[RunData]) -> tuple[float, float, dict]:
    """Thresholds from out-of-fold MEWMA statistics (cars split into folds)."""
    t2_all, pair_min = [], []
    cars = sorted({r.spec.car for r in runs})
    fold_of = {c: i % FOLDS for i, c in enumerate(cars)}
    for f in range(FOLDS):
        train = [r for r in runs if fold_of[r.spec.car] != f]
        test = [r for r in runs if fold_of[r.spec.car] == f]
        m = fit_healthy(*_stack(train), SIGNALS, CONTEXT)
        for r in test:
            t2 = mewma_t2(m, r)
            t2_all.append(t2)
            pair_min.append(np.minimum(t2[1:], t2[:-1]))
    t2c = np.concatenate(t2_all)
    pm = np.concatenate(pair_min)
    watch = float(np.quantile(t2c, 0.995))
    alert = float(max(pm.max() * 1.25, watch * 1.5))
    stats = {
        "heldout_laps": int(len(t2c)),
        "t2_median": round(float(np.median(t2c)), 2),
        "t2_p99": round(float(np.quantile(t2c, 0.99)), 2),
        "t2_max": round(float(t2c.max()), 2),
        "two_lap_max": round(float(pm.max()), 2),
    }
    return watch, alert, stats


def learn_signatures(model: HealthModel, runs: list[RunData]) -> dict[str, Signature]:
    """Per fault type: z = severity * (vector + load_gain * x_load), by least squares."""
    by_type: dict[str, list[RunData]] = {}
    for r in runs:
        by_type.setdefault(r.spec.faults[0][0], []).append(r)
    sigs: dict[str, Signature] = {}
    for ftype, rs in sorted(by_type.items()):
        Z, S, X = [], [], []
        for r in rs:
            for i in range(len(r.t_end)):
                if r.severity[i] > 0.02:
                    Z.append(model.zscores(r.context[i], r.signals[i]))
                    S.append(r.severity[i])
                    X.append(model.load_x(r.context[i]))
        Z, S, X = np.array(Z), np.array(S), np.array(X)
        D = np.column_stack([S, S * X])
        B = np.linalg.lstsq(D, Z, rcond=None)[0]  # (2, n_signals)
        spec = FAULT_TYPES[ftype]
        sig = Signature(
            fault=ftype,
            vector=B[0],
            load_gain=B[1],
            fail_amplitude=1.0,
            shape=spec.shape,
            shape_range=(1.0, 3.5),
            causes_failure=spec.causes_failure,
            n_runs=len(rs),
        )
        model.signatures = {**model.signatures, ftype: sig}
        # amplitude per unit of true severity -> amplitude at failure (severity 1)
        ratios, shapes = [], []
        for r in rs:
            amps = np.array(
                [
                    model.amplitudes(model.zscores(r.context[i], r.signals[i]), r.context[i])[ftype]
                    for i in range(len(r.t_end))
                ]
            )
            strong = r.severity > 0.3
            ratios += list(amps[strong, 0] / r.severity[strong])
            if spec.causes_failure and len(r.t_end) >= 6:
                fit = fit_growth(r.t_mid, amps[:, 0], 1.0, SHAPE_GRID, float(amps[:, 1].mean()))
                if fit is not None:
                    shapes.append(fit.p)
        sig.fail_amplitude = float(np.median(ratios)) if ratios else 1.0
        if shapes:
            lo, hi = np.quantile(shapes, [0.15, 0.85])
            sig.shape = float(np.median(shapes))
            sig.shape_range = (max(1.0, float(lo) - 0.25), min(4.0, float(hi) + 0.25))
        sigs[ftype] = sig
    return sigs


def classification_report(model: HealthModel, runs: list[RunData]) -> dict:
    """Top-1 accuracy of the diagnosis on fault laps with severity > 0.25 (training data)."""
    hits: dict[str, list[bool]] = {}
    for r in runs:
        ftype = r.spec.faults[0][0]
        e = np.zeros(len(model.signals))
        for i in range(len(r.t_end)):
            z = model.zscores(r.context[i], r.signals[i])
            e = model.ewma_lambda * z + (1 - model.ewma_lambda) * e
            if r.severity[i] > 0.25:
                top = model.diagnose(e)["faults"][0]["fault"]
                hits.setdefault(ftype, []).append(top == ftype)
    return {k: round(float(np.mean(v)), 3) for k, v in sorted(hits.items())}


def train(dataset_id: str = TRAIN_DATASET, workers: int | None = None) -> HealthModel:
    t_start = time.time()
    healthy_specs, fault_specs = plan_runs(dataset_id)
    workers = workers or min(8, os.cpu_count() or 2)
    print(
        f"Simulating {len(healthy_specs)} healthy + {len(fault_specs)} fault runs "
        f"on {dataset_id} with {workers} workers ..."
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        healthy = list(ex.map(extract_run, healthy_specs))
        faulty = list(ex.map(extract_run, fault_specs))
    print(f"  simulated in {time.time() - t_start:.0f}s")

    watch, alert, stats = calibrate_thresholds(healthy)
    model = fit_healthy(*_stack(healthy), SIGNALS, CONTEXT)
    model.watch_threshold, model.alert_threshold = watch, alert
    loads = np.array(
        [lap_load(dict(zip(CONTEXT, c, strict=True))) for r in healthy for c in r.context]
    )
    model.load_mean, model.load_std = float(loads.mean()), float(max(loads.std(), 1e-6))
    model.signatures = learn_signatures(model, faulty)
    acc = classification_report(model, faulty)
    model.meta.update(
        {
            "trained_on": dataset_id,
            "class": TRAIN_CLASS,
            "cars": sorted({r.spec.car for r in healthy}),
            "healthy_runs": len(healthy),
            "rain_augmented_runs": sum(bool(r.spec.rain) for r in healthy + faulty),
            "fault_runs": len(faulty),
            "threshold_calibration": stats,
            "training_diagnosis_accuracy": acc,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    print(
        f"  healthy laps: {model.meta['n_train_laps']} "
        f"(outliers dropped: {model.meta['n_outlier_laps']})"
    )
    print(f"  thresholds: watch={watch:.1f} alert={alert:.1f}  {stats}")
    for k, s in model.signatures.items():
        top = np.argsort(-np.abs(s.vector))[:3]
        desc = ", ".join(f"{SIGNALS[i]} {s.vector[i]:+.1f}" for i in top)
        print(
            f"  {k:26s} fail_amp={s.fail_amplitude:.2f} p={s.shape:.2f} "
            f"range={s.shape_range[0]:.2f}-{s.shape_range[1]:.2f} acc={acc.get(k)} | {desc}"
        )
    print(f"done in {time.time() - t_start:.0f}s")
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=TRAIN_DATASET)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    model = train(args.dataset, args.workers)
    model.save(MODEL_PATH)
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()

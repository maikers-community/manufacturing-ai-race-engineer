"""Predictive-maintenance maths on synthetic data (fast, no race data needed)."""

import numpy as np
import pytest

from app.pm.features import CONTEXT, SIGNALS, _expanding_median
from app.pm.model import HealthModel, Signature, fit_growth, fit_healthy, get_model
from app.pm.runs import RunData, RunSpec
from app.pm.train import calibrate_thresholds, learn_signatures


def toy_model(n_sig=4, signatures=None) -> HealthModel:
    return HealthModel(
        signals=[f"s{i}" for i in range(n_sig)],
        context=["a"],
        x_mean=np.zeros(1),
        x_std=np.ones(1),
        coef=np.zeros((2, n_sig)),
        resid_std=np.ones(n_sig),
        corr=np.eye(n_sig),
        ewma_lambda=0.35,
        watch_threshold=30,
        alert_threshold=60,
        signatures=signatures or {},
    )


def sig(name, vec, causes=True) -> Signature:
    return Signature(name, np.array(vec, float), 1.0, 2.0, (1.5, 2.5), causes)


def test_fit_healthy_recovers_linear_relations():
    rng = np.random.default_rng(0)
    ctx = rng.normal(size=(2000, 3))
    true = np.array([[1.0, 0.0], [2.0, -1.0], [0.0, 0.5]])
    sig_vals = 10 + ctx @ true + rng.normal(scale=[0.1, 0.2], size=(2000, 2))
    m = fit_healthy(ctx, sig_vals, ["y1", "y2"], ["a", "b", "c"])
    assert np.allclose(m.predict(ctx[:5]), (10 + ctx[:5] @ true), atol=0.05)
    assert m.resid_std == pytest.approx([0.1, 0.2], rel=0.1)
    z = m.zscores(ctx[0], sig_vals[0])
    assert z.shape == (2,) and np.all(np.abs(z) < 5)


def test_fit_healthy_drops_gross_outliers():
    rng = np.random.default_rng(1)
    ctx = rng.normal(size=(500, 2))
    y = (ctx @ np.array([1.0, -1.0]))[:, None] + rng.normal(scale=0.1, size=(500, 1))
    y[:10] += 50  # broken laps must not distort the healthy model
    m = fit_healthy(ctx, y, ["y"], ["a", "b"])
    assert m.meta["n_outlier_laps"] >= 10
    assert m.resid_std[0] == pytest.approx(0.1, rel=0.15)


def test_t2_and_ewma_scaling():
    m = toy_model()
    z = np.array([1.0, 0, 0, 0])
    assert m.t2(np.zeros(4)) == 0
    assert m.t2(z, smoothed=False) == pytest.approx(1.0)
    # an EWMA vector has smaller variance, so the same value is more significant
    assert m.t2(z) == pytest.approx(1.0 / (0.35 / 1.65))


def test_diagnose_picks_matching_signature_and_unknown():
    m = toy_model(signatures={"a": sig("a", [5, -5, 0, 0]), "b": sig("b", [0, 0, 5, 0])})
    d = m.diagnose(np.array([2.0, -2.1, 0.1, 0.0]))
    assert d["faults"][0]["fault"] == "a" and d["faults"][0]["probability"] > 0.9
    assert d["faults"][0]["explained"] > 0.95
    # an anomaly on a channel no signature uses -> unknown wins
    u = m.diagnose(np.array([0, 0, 0, 4.0]))
    assert u["unknown"] > max(f["probability"] for f in u["faults"])
    # opposite direction is not evidence for a fault (amplitude must be >= 0)
    neg = m.diagnose(np.array([-2.0, 2.0, 0, 0]))
    assert neg["faults"][0]["fault"] != "a" or neg["faults"][0]["explained"] == 0


def test_amplitudes_with_load_gain():
    s = sig("a", [4, 0, 2, 0])
    s.load_gain = np.array([2.0, 0, 0, 0])
    m = toy_model(signatures={"a": s})
    m.context = list(CONTEXT)
    m.load_mean, m.load_std = 0.5, 0.1
    ctx = np.zeros(len(CONTEXT))
    ctx[CONTEXT.index("throttle_mean")] = 70.0  # load 0.7 -> x = +2
    ctx[CONTEXT.index("pace")] = 1.0
    sev = 0.3
    z = sev * (s.vector + s.load_gain * 2.0)
    a, se = m.amplitudes(z, ctx)["a"]
    assert a == pytest.approx(sev, abs=1e-9) and se > 0
    # without the load correction the severity would be overestimated
    assert m.amplitudes(z)["a"][0] > sev * 1.3


def test_fit_growth_recovers_failure_time():
    rng = np.random.default_rng(2)
    onset, ttf, p = 1000.0, 7200.0, 2.2
    t = np.arange(onset - 1800, onset + 0.55 * ttf, 210.0)
    true = np.clip((t - onset) / ttf, 0, None) ** p
    a = np.clip(true + rng.normal(scale=0.004, size=len(t)), 0, None)
    fit = fit_growth(t, a, 1.0, np.linspace(1.8, 2.6, 6), sigma=0.004)
    assert fit is not None
    assert fit.t_fail == pytest.approx(onset + ttf, rel=0.06)
    assert fit.t_fail_low <= onset + ttf <= fit.t_fail_high
    assert fit.t_fail_low >= t[-1]  # never predicts a failure in the past


def test_fit_growth_needs_data():
    assert fit_growth(np.arange(3.0), np.ones(3), 1.0, np.array([2.0]), 0.01) is None
    assert fit_growth(np.arange(6.0), np.zeros(6), 1.0, np.array([2.0]), 0.01) is None


def test_expanding_median_uses_only_the_past():
    vals = np.array([10, 12, 11, 50, 13, 12, 14, 9, 11, 60.0])
    mask = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], bool)
    full = _expanding_median(vals, mask)
    for n in range(1, len(vals) + 1):
        np.testing.assert_array_equal(_expanding_median(vals[:n], mask[:n]), full[:n])
    assert np.isnan(full[:5]).all()  # fewer than 5 clean laps -> no reference yet
    assert full[5] == 12


def test_save_load_roundtrip(tmp_path):
    s = sig("cooling_leak", [1, 2, 3, 4])
    s.load_gain = np.array([0.1, 0, 0, 0])
    m = toy_model(signatures={"cooling_leak": s})
    m.meta = {"trained_on": "x"}
    m.save(tmp_path / "m.json")
    m2 = HealthModel.load(tmp_path / "m.json")
    assert m2.signatures["cooling_leak"].load_gain[0] == pytest.approx(0.1)
    assert m2.alert_threshold == 60 and m2.meta["trained_on"] == "x"
    bad = m.to_dict() | {"version": 999}
    with pytest.raises(ValueError):
        HealthModel.from_dict(bad)
    with pytest.raises(FileNotFoundError, match="app.pm.train"):
        HealthModel.load(tmp_path / "missing.json")


def _run(car, ctx, signals, sev=None, fault=None):
    n = len(ctx)
    t = np.arange(n) * 210.0
    spec = RunSpec("toy", car, 0, [(fault, 0.0, 1.0)] if fault else [])
    return RunData(
        spec, t, t - 105, ctx, signals, np.zeros(n) if sev is None else sev, np.arange(n)
    )


def test_training_steps_learn_thresholds_and_signatures():
    rng = np.random.default_rng(3)
    n_ctx, n_sig = len(CONTEXT), len(SIGNALS)
    mix = rng.normal(size=(n_ctx, n_sig))

    def healthy_ctx(n):
        c = rng.normal(size=(n, n_ctx))
        c[:, CONTEXT.index("pace")] = rng.uniform(0.5, 1.0, n)
        c[:, CONTEXT.index("throttle_mean")] = rng.uniform(40, 80, n)
        return c

    def healthy_sig(c):
        return c @ mix + rng.normal(scale=0.1, size=(len(c), n_sig))

    runs = []
    for car in "ABCDEF":
        c = healthy_ctx(150)
        runs.append(_run(car, c, healthy_sig(c)))

    watch, alert, stats = calibrate_thresholds(runs)
    assert 0 < watch < alert
    assert stats["heldout_laps"] == 900
    # healthy T^2 of an n-dim EWMA chart is around n
    assert n_sig * 0.5 < stats["t2_median"] < n_sig * 2

    m = fit_healthy(
        np.vstack([r.context for r in runs]),
        np.vstack([r.signals for r in runs]),
        SIGNALS,
        CONTEXT,
    )
    loads = np.array(
        [c[CONTEXT.index("throttle_mean")] / 100 * c[0] for r in runs for c in r.context]
    )
    m.load_mean, m.load_std = float(loads.mean()), float(loads.std())

    # fault runs: at failure signal 0 is 80 sigma high (more at high load), signal 2 30 low
    # (real faults reach 100-250 sigma, see app/pm/model.json)
    true_vec = np.zeros(n_sig)
    true_vec[0], true_vec[2] = 80.0, -30.0
    true_gain = np.zeros(n_sig)
    true_gain[0] = 20.0
    faulty = []
    for car in "ABCDEF":
        c = healthy_ctx(60)
        sev = np.linspace(0, 1, 60) ** 2
        x = np.array([m.load_x(ci) for ci in c])
        z_fault = sev[:, None] * (true_vec + true_gain * x[:, None])
        faulty.append(_run(car, c, healthy_sig(c) + z_fault * m.resid_std, sev, "cooling_leak"))
    s = learn_signatures(m, faulty)["cooling_leak"]
    assert s.vector == pytest.approx(true_vec, abs=1.0)
    assert s.load_gain == pytest.approx(true_gain, abs=1.0)
    assert s.fail_amplitude == pytest.approx(1.0, abs=0.1)
    assert 1.5 <= s.shape <= 2.5  # learned growth exponent close to the true 2
    assert s.causes_failure is True


def test_shipped_model_was_trained_on_a_different_race():
    """The scenarios replay Le Mans 2024; the model must be trained on another race."""
    m = get_model()
    assert m.meta["trained_on"] == "wec-2023-le-mans-race"
    assert set(m.signatures) == {
        "cooling_leak",
        "gearbox_bearing",
        "brake_disc_fr",
        "slow_puncture_rl",
        "hybrid_battery_overheat",
        "sensor_drift_coolant",
    }
    assert m.signatures["sensor_drift_coolant"].causes_failure is False
    assert 0 < m.watch_threshold < m.alert_threshold
    assert m.meta["rain_augmented_runs"] > 0

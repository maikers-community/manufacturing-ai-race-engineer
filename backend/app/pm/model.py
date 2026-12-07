"""The predictive-maintenance model and its maths.

1. **Healthy-behaviour model** - one ridge regression per monitored signal, predicting the
   per-lap value from the lap context. Residuals are standardised (z-scores) and their
   correlation matrix C is kept: sensors that normally move together (e.g. all four brake
   temperatures) are not counted as independent evidence.
2. **Anomaly score** - a multivariate EWMA of the z-vectors and its Hotelling T^2 statistic
   (MEWMA chart). Slow drifts accumulate; single noisy laps do not.
3. **Diagnosis** - every fault type has a learned *signature*: the z-vector it produces per
   unit of severity. For each type we fit the amplitude along its signature (generalised
   likelihood ratio) and measure how much of the anomaly it explains. Anything poorly
   explained by all signatures is reported as an unknown anomaly.
4. **Prognosis** - the amplitude history of the diagnosed fault is fitted with a power-law
   growth a(t) = c (t - t0)^p (p learned per fault type from training failures) and
   extrapolated to the amplitude at which that component failed in training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "model.json"
MODEL_VERSION = 1


# ----------------------------------------------------------------- healthy model
@dataclass
class Signature:
    fault: str
    vector: np.ndarray  # z-vector per unit severity
    fail_amplitude: float  # amplitude at which the component failed in training
    shape: float  # typical growth exponent p
    shape_range: tuple[float, float]
    causes_failure: bool
    n_runs: int = 0
    # some effects scale with engine load: z = severity * (vector + load_gain * x_load)
    load_gain: np.ndarray | None = None

    def at_load(self, x_load: float | None) -> np.ndarray:
        if self.load_gain is None or x_load is None:
            return self.vector
        return self.vector + self.load_gain * x_load

    def to_dict(self) -> dict:
        return {
            "fault": self.fault,
            "vector": [round(float(v), 5) for v in self.vector],
            "load_gain": None
            if self.load_gain is None
            else [round(float(v), 5) for v in self.load_gain],
            "fail_amplitude": round(self.fail_amplitude, 4),
            "shape": round(self.shape, 3),
            "shape_range": [round(x, 3) for x in self.shape_range],
            "causes_failure": self.causes_failure,
            "n_runs": self.n_runs,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Signature:
        return cls(
            fault=d["fault"],
            vector=np.array(d["vector"], float),
            fail_amplitude=float(d["fail_amplitude"]),
            shape=float(d["shape"]),
            shape_range=(float(d["shape_range"][0]), float(d["shape_range"][1])),
            causes_failure=bool(d["causes_failure"]),
            n_runs=int(d.get("n_runs", 0)),
            load_gain=None if d.get("load_gain") is None else np.array(d["load_gain"], float),
        )


@dataclass
class HealthModel:
    signals: list[str]
    context: list[str]
    x_mean: np.ndarray
    x_std: np.ndarray
    coef: np.ndarray  # (1 + n_context, n_signals)
    resid_std: np.ndarray  # (n_signals,)
    corr: np.ndarray  # (n_signals, n_signals) correlation of standardised residuals
    ewma_lambda: float = 0.35
    watch_threshold: float = 0.0
    alert_threshold: float = 0.0
    signatures: dict[str, Signature] = field(default_factory=dict)
    load_mean: float = 0.0
    load_std: float = 1.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.corr_inv = np.linalg.inv(self.corr)
        self.ewma_var = self.ewma_lambda / (2.0 - self.ewma_lambda)

    # -------------------------------------------------------------- residuals
    def _design(self, ctx: np.ndarray) -> np.ndarray:
        ctx = np.atleast_2d(ctx)
        xs = (ctx - self.x_mean) / self.x_std
        return np.hstack([np.ones((len(xs), 1)), xs])

    def predict(self, ctx: np.ndarray) -> np.ndarray:
        out = self._design(ctx) @ self.coef
        return out[0] if np.ndim(ctx) == 1 else out

    def zscores(self, ctx: np.ndarray, sig: np.ndarray) -> np.ndarray:
        return (np.asarray(sig) - self.predict(ctx)) / self.resid_std

    def load_x(self, ctx: np.ndarray | None) -> float | None:
        """Standardised engine load of a lap (throttle x pace) - scales some fault effects."""
        if ctx is None:
            return None
        c = dict(zip(self.context, ctx, strict=True))
        return (lap_load(c) - self.load_mean) / self.load_std

    def t2(self, z: np.ndarray, smoothed: bool = True) -> float:
        """Hotelling T^2 of a (EWMA-smoothed) z-vector."""
        v = float(z @ self.corr_inv @ z)
        return v / self.ewma_var if smoothed else v

    # -------------------------------------------------------------- diagnosis
    def amplitudes(
        self, z: np.ndarray, ctx: np.ndarray | None = None
    ) -> dict[str, tuple[float, float]]:
        """Per fault type: (amplitude along its signature, standard error), amplitude >= 0.

        With the lap context the signature is adjusted to the lap's engine load, so the
        amplitude estimates the fault's severity rather than severity x load.
        """
        out = {}
        x = self.load_x(ctx)
        for k, s in self.signatures.items():
            v = s.at_load(x)
            w = v @ self.corr_inv
            info = float(w @ v)
            a = float(w @ z) / info
            out[k] = (max(a, 0.0), 1.0 / np.sqrt(info))
        return out

    def diagnose(self, e: np.ndarray, sharpness: float = 12.0) -> dict:
        """Which known fault best explains the smoothed residual vector e?

        explained_k = share of the anomaly's T^2 removed by the best fit along signature k
        (in [0, 1]). Probabilities are a softmax over the explained shares, with an
        'unknown' option worth UNKNOWN_EXPLAINED - patterns that no signature explains
        well end up as unknown.
        """
        total = float(e @ self.corr_inv @ e)
        rows = []
        for k, s in self.signatures.items():
            w = s.vector @ self.corr_inv
            info = float(w @ s.vector)
            proj = float(w @ e)
            a = max(proj / info, 0.0)
            explained = (proj * proj / info) / total if (proj > 0 and total > 0) else 0.0
            rows.append({"fault": k, "amplitude": a, "explained": min(explained, 1.0)})
        logits = np.array([r["explained"] for r in rows] + [UNKNOWN_EXPLAINED]) * sharpness
        p = np.exp(logits - logits.max())
        p /= p.sum()
        for r, pk in zip(rows, p[:-1], strict=True):
            r["probability"] = float(pk)
        rows.sort(key=lambda r: -r["probability"])
        return {"faults": rows, "unknown": float(p[-1])}

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "version": MODEL_VERSION,
            "signals": self.signals,
            "context": self.context,
            "x_mean": self.x_mean.round(6).tolist(),
            "x_std": self.x_std.round(6).tolist(),
            "coef": self.coef.round(6).tolist(),
            "resid_std": self.resid_std.round(6).tolist(),
            "corr": self.corr.round(6).tolist(),
            "ewma_lambda": self.ewma_lambda,
            "watch_threshold": round(self.watch_threshold, 3),
            "alert_threshold": round(self.alert_threshold, 3),
            "signatures": {k: s.to_dict() for k, s in self.signatures.items()},
            "load_mean": round(self.load_mean, 6),
            "load_std": round(self.load_std, 6),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> HealthModel:
        if d.get("version") != MODEL_VERSION:
            raise ValueError(f"Model version {d.get('version')} != {MODEL_VERSION}; retrain")
        return cls(
            signals=list(d["signals"]),
            context=list(d["context"]),
            x_mean=np.array(d["x_mean"], float),
            x_std=np.array(d["x_std"], float),
            coef=np.array(d["coef"], float),
            resid_std=np.array(d["resid_std"], float),
            corr=np.array(d["corr"], float),
            ewma_lambda=float(d["ewma_lambda"]),
            watch_threshold=float(d["watch_threshold"]),
            alert_threshold=float(d["alert_threshold"]),
            signatures={k: Signature.from_dict(v) for k, v in d["signatures"].items()},
            load_mean=float(d.get("load_mean", 0.0)),
            load_std=float(d.get("load_std", 1.0)),
            meta=dict(d.get("meta", {})),
        )

    def save(self, path: Path = MODEL_PATH) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> HealthModel:
        if not path.exists():
            raise FileNotFoundError(
                f"No predictive-maintenance model at {path}. "
                "Train it: uv run python -m app.pm.train"
            )
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def get_model() -> HealthModel:
    """The trained model shipped with the app (app/pm/model.json), loaded once."""
    return HealthModel.load(MODEL_PATH)


UNKNOWN_EXPLAINED = 0.55  # an 'unknown' anomaly competes as if it explained 55%


def lap_load(ctx: dict) -> float:
    """Average engine load proxy of a lap: mean throttle (0..1) x relative pace."""
    return ctx["throttle_mean"] / 100.0 * min(ctx["pace"], 1.05)


# ----------------------------------------------------------------- fitting
def fit_ridge(
    ctx: np.ndarray, sig: np.ndarray, alpha: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge regression of every signal on the standardised context (intercept unpenalised)."""
    x_mean = ctx.mean(axis=0)
    x_std = ctx.std(axis=0)
    x_std[x_std < 1e-9] = 1.0
    X = np.hstack([np.ones((len(ctx), 1)), (ctx - x_mean) / x_std])
    pen = alpha * np.eye(X.shape[1])
    pen[0, 0] = 0.0
    coef = np.linalg.solve(X.T @ X + pen, X.T @ sig)
    return x_mean, x_std, coef


def fit_healthy(
    ctx: np.ndarray,
    sig: np.ndarray,
    signals: list[str],
    context: list[str],
    alpha: float = 1.0,
    outlier_z: float = 6.0,
    shrink: float = 0.05,
) -> HealthModel:
    """Fit the healthy model; a second pass drops gross outlier laps (robust to bad laps)."""
    x_mean, x_std, coef = fit_ridge(ctx, sig, alpha)
    X = np.hstack([np.ones((len(ctx), 1)), (ctx - x_mean) / x_std])
    resid = sig - X @ coef
    mad = np.median(np.abs(resid - np.median(resid, axis=0)), axis=0) * 1.4826
    mad[mad < 1e-9] = 1e-9
    keep = (np.abs(resid / mad) < outlier_z).all(axis=1)
    if keep.sum() > len(context) * 5:
        x_mean, x_std, coef = fit_ridge(ctx[keep], sig[keep], alpha)
        X = np.hstack([np.ones((len(ctx), 1)), (ctx - x_mean) / x_std])
        resid = (sig - X @ coef)[keep]
    std = resid.std(axis=0)
    std = np.maximum(std, 1e-6)
    corr = np.corrcoef((resid / std).T)
    corr = (1 - shrink) * corr + shrink * np.eye(len(signals))
    return HealthModel(
        signals=list(signals),
        context=list(context),
        x_mean=x_mean,
        x_std=x_std,
        coef=coef,
        resid_std=std,
        corr=corr,
        meta={"n_train_laps": int(keep.sum()), "n_outlier_laps": int((~keep).sum())},
    )


# ----------------------------------------------------------------- prognosis
@dataclass
class GrowthFit:
    t0: float
    c: float
    p: float
    sse: float
    t_fail: float
    t_fail_low: float
    t_fail_high: float
    n: int


def fit_growth(
    t: np.ndarray,
    a: np.ndarray,
    fail_amplitude: float,
    p_grid: np.ndarray,
    sigma: float,
    t0_min: float | None = None,
    t0_step: float = 60.0,
    max_horizon: float = 12 * 3600.0,
    min_halfwidth_s: float = 240.0,
    min_halfwidth_frac: float = 0.12,
    autocorr_inflation: float = 3.0,
) -> GrowthFit | None:
    """Fit a(t) = c * max(t - t0, 0)^p over a grid of onsets t0 and exponents p.

    Returns the best fit and the range of failure times over all (t0, p) whose error is
    within 4 sigma^2 of the best (an approximate 2-parameter confidence region). The range
    is never narrower than about one lap or 12% of the remaining time: lap-level data cannot
    pin a failure time down more precisely than that.
    """
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    if len(t) < 4 or a.max() <= 0:
        return None
    t_last = float(t[-1])
    lo = float(t[0]) - 6 * 3600 if t0_min is None else t0_min
    # the onset must precede the first clearly positive amplitude
    clear = np.flatnonzero(a > 3 * sigma)
    hi = float(t[clear[0]]) if len(clear) else t_last
    t0s = np.arange(lo, hi, t0_step)
    if len(t0s) == 0:
        return None
    results = []  # (sse, t0, p, c)
    for p in p_grid:
        u = np.maximum(t[None, :] - t0s[:, None], 0.0) ** p  # (n_t0, n)
        uu = (u * u).sum(axis=1)
        ok = uu > 0
        c = np.where(ok, (u * a[None, :]).sum(axis=1) / np.where(ok, uu, 1.0), 0.0)
        c = np.maximum(c, 0.0)
        sse = ((a[None, :] - c[:, None] * u) ** 2).sum(axis=1)
        for j in np.flatnonzero(ok & (c > 0)):
            results.append((float(sse[j]), float(t0s[j]), float(p), float(c[j])))
    if not results:
        return None
    results.sort()
    sse_min = results[0][0]
    n = len(t)
    # lap-to-lap errors are correlated (stints, safety cars), so the effective number of
    # independent points is smaller than n: inflate the noise variance accordingly
    var = autocorr_inflation * max(sigma * sigma, sse_min / max(n - 3, 1))

    def fail_time(t0: float, p: float, c: float) -> float:
        return min(t0 + (fail_amplitude / c) ** (1.0 / p), t_last + max_horizon)

    best = results[0]
    accepted = [fail_time(r[1], r[2], r[3]) for r in results if r[0] <= sse_min + 4 * var]
    tf = fail_time(best[1], best[2], best[3])
    half = max(min_halfwidth_s, min_halfwidth_frac * max(tf - t_last, 0.0))
    return GrowthFit(
        t0=best[1],
        c=best[3],
        p=best[2],
        sse=sse_min,
        t_fail=tf,
        t_fail_low=max(min(min(accepted), tf - half), t_last),
        t_fail_high=max(max(accepted), tf + half),
        n=n,
    )

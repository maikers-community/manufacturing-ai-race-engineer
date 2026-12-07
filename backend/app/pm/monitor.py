"""Online health monitor for one car: processes completed laps in order, never looks ahead.

Status levels:
  ok        anomaly score below the watch threshold
  watch     score above the watch threshold (something is drifting, not yet conclusive)
  warning   score above the alert threshold on 2 consecutive scored laps
  critical  warning + a failure-causing fault predicted within CRITICAL_TTF_S
A warning clears only after QUIET_LAPS scored laps back below the watch threshold.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from app.pm.features import CarFeatureExtractor, LapFeatures
from app.pm.model import HealthModel, fit_growth
from app.sim.car_model import CarModel
from app.sim.channels import CHANNELS_BY_NAME
from app.sim.faults import FAULT_TYPES

CRITICAL_TTF_S = 1800.0
ALERT_LAPS = 2
QUIET_LAPS = 3
PROGNOSIS_MIN_PROB = 0.4
PROGNOSIS_WINDOW_S = 6 * 3600.0
STATUS_ORDER = ["ok", "watch", "warning", "critical"]


@dataclass
class LapAssessment:
    idx: int
    lap: int
    t_end: float
    flag: str
    scored: bool
    reason: str | None
    t2: float
    status: str
    z_smooth: np.ndarray
    expected: np.ndarray | None = None
    actual: np.ndarray | None = None
    diagnosis: dict | None = None
    prognosis: dict | None = None
    episode_start_t: float | None = None
    first_warning_t: float | None = None
    first_critical_t: float | None = None
    classic_level: str = "ok"
    classic_channels: list[str] = field(default_factory=list)
    classic_first_warn_t: float | None = None
    classic_first_alarm_t: float | None = None


class HealthMonitor:
    def __init__(self, car: CarModel, model: HealthModel):
        self.car = car
        self.model = model
        self.fx = CarFeatureExtractor(car)
        self.failure_time = car.failure_time
        self.rows: list[LapAssessment] = []
        self._e = np.zeros(len(model.signals))
        self._amp: dict[str, list[tuple[float, float, float]]] = {
            k: [] for k in model.signatures
        }  # fault -> [(t, amplitude, std err)]
        self._n_alert = 0
        self._n_quiet = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------- stepping
    def _laps_done(self, t: float) -> int:
        """Number of laps completed by time t (laps after a failure never happen)."""
        limit = t if self.failure_time is None else min(t, self.failure_time)
        return int(np.searchsorted(self.car._ends, limit, side="right"))

    def advance_to(self, t: float) -> int:
        n = self._laps_done(t)
        with self._lock:
            while len(self.rows) < n:
                self.rows.append(self._step(self.fx.lap(len(self.rows))))
        return n

    def _step(self, lf: LapFeatures) -> LapAssessment:
        m = self.model
        prev = self.rows[-1] if self.rows else None
        status = prev.status if prev else "ok"
        t2 = prev.t2 if prev else 0.0
        expected = actual = None
        if lf.scoreable:
            expected = m.predict(lf.context)
            actual = lf.signals
            z = (actual - expected) / m.resid_std
            self._e = m.ewma_lambda * z + (1 - m.ewma_lambda) * self._e
            t2 = m.t2(self._e)
            # a lap's amplitude is a lap average: time-stamp it at mid-lap
            t_mid = (lf.t_start + lf.t_end) / 2
            for k, (a, se) in m.amplitudes(z, lf.context).items():
                self._amp[k].append((t_mid, a, se))
            status = self._next_status(status, t2)

        a_row = LapAssessment(
            idx=lf.idx,
            lap=lf.lap,
            t_end=lf.t_end,
            flag=lf.flag,
            scored=lf.scoreable,
            reason=lf.reason,
            t2=t2,
            status=status,
            z_smooth=self._e / np.sqrt(m.ewma_var),
            expected=expected,
            actual=actual,
            classic_level=lf.classic_level,
            classic_channels=lf.classic_channels,
            classic_first_warn_t=(prev.classic_first_warn_t if prev else None) or lf.classic_warn_t,
            classic_first_alarm_t=(prev.classic_first_alarm_t if prev else None)
            or lf.classic_alarm_t,
        )
        # carry the last measured values through unscored laps (for the explanation)
        if not lf.scoreable and prev is not None:
            a_row.expected, a_row.actual = prev.expected, prev.actual

        if status == "ok":
            return a_row
        # ---- anomaly episode bookkeeping
        in_episode = prev is not None and prev.status != "ok"
        a_row.episode_start_t = prev.episode_start_t if in_episode else lf.t_end
        a_row.first_warning_t = prev.first_warning_t if in_episode else None
        a_row.first_critical_t = prev.first_critical_t if in_episode else None
        a_row.diagnosis = m.diagnose(self._e) if lf.scoreable else (prev and prev.diagnosis)
        if a_row.diagnosis is None:
            a_row.diagnosis = m.diagnose(self._e)
        if status in ("warning", "critical"):
            a_row.prognosis = self._prognosis(a_row) if lf.scoreable else (prev and prev.prognosis)
            if a_row.prognosis and a_row.prognosis["t_fail"] - lf.t_end <= CRITICAL_TTF_S:
                status = a_row.status = "critical"
            elif status == "critical":  # stays critical once reached in this episode
                pass
        if status in ("warning", "critical") and a_row.first_warning_t is None:
            a_row.first_warning_t = lf.t_end
        if status == "critical" and a_row.first_critical_t is None:
            a_row.first_critical_t = lf.t_end
        return a_row

    def _next_status(self, status: str, t2: float) -> str:
        m = self.model
        self._n_alert = self._n_alert + 1 if t2 >= m.alert_threshold else 0
        self._n_quiet = self._n_quiet + 1 if t2 < m.watch_threshold else 0
        if status in ("warning", "critical"):
            return "ok" if self._n_quiet >= QUIET_LAPS else status
        if self._n_alert >= ALERT_LAPS:
            return "warning"
        return "watch" if t2 >= m.watch_threshold else "ok"

    def _prognosis(self, row: LapAssessment) -> dict | None:
        diag = row.diagnosis
        if not diag:
            return None
        top = diag["faults"][0]
        sig = self.model.signatures[top["fault"]]
        if not sig.causes_failure or top["probability"] < PROGNOSIS_MIN_PROB:
            return None
        hist = self._amp[top["fault"]]
        start = max(row.t_end - PROGNOSIS_WINDOW_S, (row.episode_start_t or row.t_end) - 7200)
        pts = [(t, a, se) for t, a, se in hist if t >= start]
        if len(pts) < 4:
            return None
        t = np.array([p[0] for p in pts])
        a = np.array([p[1] for p in pts])
        sigma = float(np.median([p[2] for p in pts]))
        lo, hi = sig.shape_range
        fit = fit_growth(t, a, sig.fail_amplitude, np.linspace(lo, hi, 6), sigma)
        if fit is None:
            return None
        current = float(fit.c * max(row.t_end - fit.t0, 0.0) ** fit.p)
        return {
            "fault": top["fault"],
            "t_fail": fit.t_fail,
            "t_fail_low": fit.t_fail_low,
            "t_fail_high": fit.t_fail_high,
            "onset_estimate_t": fit.t0,
            "severity": min(current / sig.fail_amplitude, 1.0),
            "growth_exponent": fit.p,
            "points": fit.n,
        }

    # -------------------------------------------------------------- outputs
    def assess(self, t: float, history: bool = True) -> dict:
        n = self.advance_to(t)
        m = self.model
        failed = self.failure_time is not None and t >= self.failure_time
        base = {
            "t": round(t, 3),
            "model": {
                "trained_on": m.meta.get("trained_on"),
                "watch_threshold": m.watch_threshold,
                "alert_threshold": m.alert_threshold,
            },
            "car_failed": failed,
        }
        if n == 0:
            return {
                **base,
                "status": "ok",
                "lap": None,
                "scored_laps": 0,
                "anomaly": {"score": 0.0, "watch": m.watch_threshold, "alert": m.alert_threshold},
                "contributors": [],
                "diagnosis": [],
                "unknown_probability": 0.0,
                "prognosis": None,
                "episode": None,
                "classic": {
                    "level": "ok",
                    "channels": [],
                    "first_warn_t": None,
                    "first_alarm_t": None,
                },
                "history": [] if history else None,
            }
        r = self.rows[n - 1]
        out = {
            **base,
            "status": r.status,
            "lap": r.lap,
            "lap_t_end": round(r.t_end, 3),
            "scored_laps": sum(1 for x in self.rows[:n] if x.scored),
            "last_lap_scored": r.scored,
            "last_lap_reason": r.reason,
            "anomaly": {
                "score": round(r.t2, 2),
                "watch": m.watch_threshold,
                "alert": m.alert_threshold,
            },
            "contributors": self._contributors(r),
            "diagnosis": self._diagnosis_out(r),
            "unknown_probability": round(r.diagnosis["unknown"], 3) if r.diagnosis else 0.0,
            "prognosis": self._prognosis_out(r, t),
            "episode": None
            if r.status == "ok"
            else {
                "start_t": r.episode_start_t,
                "first_warning_t": r.first_warning_t,
                "first_critical_t": r.first_critical_t,
            },
            "classic": {
                "level": r.classic_level,
                "channels": r.classic_channels,
                "first_warn_t": r.classic_first_warn_t,
                "first_alarm_t": r.classic_first_alarm_t,
            },
        }
        out["history"] = [self._history_row(x) for x in self.rows[:n]] if history else None
        return out

    def _contributors(self, r: LapAssessment, top: int = 6) -> list[dict]:
        if r.expected is None:
            return []
        order = np.argsort(-np.abs(r.z_smooth))[:top]
        out = []
        for i in order:
            name = self.model.signals[i]
            spec = CHANNELS_BY_NAME.get(name)
            out.append(
                {
                    "channel": name,
                    "label": spec.label if spec else name,
                    "unit": spec.unit if spec else "",
                    "actual": round(float(r.actual[i]), 3),
                    "expected": round(float(r.expected[i]), 3),
                    "z": round(float(r.z_smooth[i]), 2),
                }
            )
        return out

    def _diagnosis_out(self, r: LapAssessment) -> list[dict]:
        if not r.diagnosis or r.status == "ok":
            return []
        out = []
        for d in r.diagnosis["faults"]:
            ft = FAULT_TYPES.get(d["fault"])
            sig = self.model.signatures[d["fault"]]
            out.append(
                {
                    "fault": d["fault"],
                    "component": ft.component if ft else d["fault"],
                    "description": ft.description if ft else "",
                    "failure_mode": ft.failure_mode if ft else "",
                    "causes_failure": sig.causes_failure,
                    "probability": round(d["probability"], 3),
                    "explained": round(d["explained"], 3),
                    "severity": round(min(d["amplitude"] / sig.fail_amplitude, 1.0), 3),
                }
            )
        return out

    def _prognosis_out(self, r: LapAssessment, t: float) -> dict | None:
        p = r.prognosis
        if not p or r.status not in ("warning", "critical"):
            return None
        ft = FAULT_TYPES.get(p["fault"])
        return {
            "fault": p["fault"],
            "failure_mode": ft.failure_mode if ft else "",
            "predicted_failure_t": round(p["t_fail"], 1),
            "predicted_failure_low_t": round(p["t_fail_low"], 1),
            "predicted_failure_high_t": round(p["t_fail_high"], 1),
            "ttf_s": round(max(p["t_fail"] - t, 0.0), 1),
            "ttf_low_s": round(max(p["t_fail_low"] - t, 0.0), 1),
            "ttf_high_s": round(max(p["t_fail_high"] - t, 0.0), 1),
            "onset_estimate_t": round(p["onset_estimate_t"], 1),
            "severity": round(p["severity"], 3),
            "based_on_laps": p["points"],
        }

    def _history_row(self, x: LapAssessment) -> dict:
        top = x.diagnosis["faults"][0] if x.diagnosis and x.status != "ok" else None
        p = x.prognosis if x.status in ("warning", "critical") else None
        return {
            "lap": x.lap,
            "t": round(x.t_end, 1),
            "scored": x.scored,
            "score": round(x.t2, 2) if x.scored else None,
            "status": x.status,
            "top_fault": top["fault"] if top else None,
            "top_probability": round(top["probability"], 3) if top else None,
            "predicted_failure_t": round(p["t_fail"], 1) if p else None,
            "predicted_failure_low_t": round(p["t_fail_low"], 1) if p else None,
            "predicted_failure_high_t": round(p["t_fail_high"], 1) if p else None,
            "classic": x.classic_level,
        }


def status_rank(s: str) -> int:
    return STATUS_ORDER.index(s)

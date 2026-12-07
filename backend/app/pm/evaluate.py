"""Evaluate the predictive-maintenance model on the scenarios (Le Mans 2024 = unseen race).

    uv run python -m app.pm.evaluate

For every scenario it reports, against the hidden ground truth:
  * false alarms (warnings before the fault starts / in the clean race)
  * when the monitor first raised watch / warning / critical, and the lead time to failure
  * when a classic threshold system would first have alarmed (dense 1 Hz scan)
  * the diagnosis at the first warning and just before failure
  * the time-to-failure prediction error
"""

from __future__ import annotations

import argparse

import numpy as np

from app.config import get_settings
from app.pm.features import THRESHOLD_CHANNELS
from app.pm.model import HealthModel
from app.pm.monitor import HealthMonitor
from app.sim.channels import threshold_status
from app.sim.engine import RaceSimulator
from app.sim.scenario import Scenario, load_scenarios


def classic_first(sim: RaceSimulator, t0: float, t1: float, dt: float = 1.0) -> dict:
    """First time a classic threshold system would warn / alarm in [t0, t1].

    Only health channels count (the ones the predictive model also monitors): an empty
    energy tank or worn tyres at the end of a stint are operational, not faults.
    """
    out = {"warn_t": None, "alarm_t": None, "alarm_channel": None}
    for t in np.arange(t0, t1, dt):
        f = sim.car.frame_at(float(t))
        if f["status"] not in ("running", "pit"):
            continue
        for ch in THRESHOLD_CHANNELS:
            s = threshold_status(ch, f["channels"][ch])
            if s != "ok" and out["warn_t"] is None:
                out["warn_t"] = float(t)
            if s == "alarm":
                out["alarm_t"], out["alarm_channel"] = float(t), ch
                return out
    return out


def evaluate_scenario(sc: Scenario, model: HealthModel, dense_classic: bool = True) -> dict:
    sim = RaceSimulator(sc, raw_dir=get_settings().raw_dir)
    mon = HealthMonitor(sim.car, model)
    fault = sc.fault_instances()[0] if sc.faults else None
    fail_t = sim.failure_time
    horizon = (
        fail_t
        if fail_t is not None
        else (fault.onset_s + fault.time_to_failure_s + 3600 if fault else sim.duration)
    )
    horizon = min(horizon, sim.duration)
    mon.advance_to(horizon)
    rows = [r for r in mon.rows if r.t_end <= horizon]
    onset = fault.onset_s if fault else None

    def first(pred, after: float | None = None):
        for r in rows:
            if (after is None or r.t_end >= after) and pred(r):
                return r
        return None

    pre = [r for r in rows if onset is None or r.t_end < onset]
    res: dict = {
        "scenario": sc.id,
        "fault": fault.type if fault else None,
        "onset_t": onset,
        "failure_t": fail_t,
        "laps_assessed": len(rows),
        "laps_scored": sum(r.scored for r in rows),
        "false_warning_laps": sum(r.status in ("warning", "critical") for r in pre),
        "false_watch_laps": sum(r.status == "watch" for r in pre),
        "max_score_before_onset": round(max((r.t2 for r in pre), default=0.0), 1),
    }
    if fault is None:
        return res
    for level, pred in (
        ("watch", lambda r: r.status != "ok"),
        ("warning", lambda r: r.status in ("warning", "critical")),
        ("critical", lambda r: r.status == "critical"),
    ):
        r = first(pred, after=onset)
        res[f"{level}_t"] = r.t_end if r else None
    w = first(lambda r: r.status in ("warning", "critical"), after=onset)
    if w is not None and w.diagnosis:
        res["diagnosis_at_warning"] = w.diagnosis["faults"][0]["fault"]
        res["diagnosis_p_at_warning"] = round(w.diagnosis["faults"][0]["probability"], 3)
    last = rows[-1] if rows else None
    if last is not None and last.diagnosis and last.status != "ok":
        res["diagnosis_final"] = last.diagnosis["faults"][0]["fault"]
        res["diagnosis_p_final"] = round(last.diagnosis["faults"][0]["probability"], 3)
    # first prognosis and its error
    p = first(lambda r: r.prognosis is not None and r.status in ("warning", "critical"), onset)
    if p is not None and fail_t is not None:
        res["first_prognosis_t"] = p.t_end
        res["first_prognosis_fail_t"] = round(p.prognosis["t_fail"], 1)
        res["first_prognosis_interval"] = [
            round(p.prognosis["t_fail_low"], 1),
            round(p.prognosis["t_fail_high"], 1),
        ]
        actual = fail_t - p.t_end
        res["first_prognosis_ttf_error_pct"] = round(
            100 * (p.prognosis["t_fail"] - fail_t) / max(actual, 1.0), 1
        )
        res["first_prognosis_covers_truth"] = (
            p.prognosis["t_fail_low"] <= fail_t <= p.prognosis["t_fail_high"]
        )
    if fail_t is not None:
        progs = [r for r in rows if r.prognosis and r.status in ("warning", "critical")]
        if progs:
            errs = [abs(r.prognosis["t_fail"] - fail_t) / max(fail_t - r.t_end, 1.0) for r in progs]
            cover = [
                r.prognosis["t_fail_low"] <= fail_t <= r.prognosis["t_fail_high"] for r in progs
            ]
            res["prognosis_laps"] = len(progs)
            res["prognosis_mean_abs_error_pct"] = round(100 * float(np.mean(errs)), 1)
            res["prognosis_interval_coverage"] = round(float(np.mean(cover)), 3)
    if dense_classic:
        c = classic_first(sim, onset, horizon)
        res["classic_warn_t"] = c["warn_t"]
        res["classic_alarm_t"] = c["alarm_t"]
        res["classic_alarm_channel"] = c["alarm_channel"]
    if fail_t is not None:
        for k in ("watch", "warning", "classic_alarm"):
            tk = res.get(f"{k}_t")
            res[f"{k}_lead_s"] = None if tk is None else round(fail_t - tk, 1)
    return res


def hms(t: float | None) -> str:
    if t is None:
        return "-"
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate predictive maintenance on scenarios")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--no-classic", action="store_true", help="skip the dense threshold scan")
    args = ap.parse_args()
    model = HealthModel.load()
    scenarios = load_scenarios(get_settings().scenarios_dir)
    print(
        f"model trained on {model.meta.get('trained_on')} | "
        f"watch={model.watch_threshold:.0f} alert={model.alert_threshold:.0f}\n"
    )
    for sc in scenarios.values():
        if args.scenario and sc.id != args.scenario:
            continue
        r = evaluate_scenario(sc, model, dense_classic=not args.no_classic)
        print(f"== {sc.id}  ({r['fault'] or 'no fault'})")
        print(
            f"   false alarms before onset: warning laps={r['false_warning_laps']} "
            f"watch laps={r['false_watch_laps']} (max score {r['max_score_before_onset']})"
        )
        if r["fault"]:
            print(f"   onset {hms(r['onset_t'])}  failure {hms(r['failure_t'])}")
            print(
                f"   AI watch {hms(r.get('watch_t'))}  warning {hms(r.get('warning_t'))}  "
                f"critical {hms(r.get('critical_t'))}"
            )
            print(
                f"   classic warn {hms(r.get('classic_warn_t'))}  "
                f"alarm {hms(r.get('classic_alarm_t'))} ({r.get('classic_alarm_channel')})"
            )
            if r["failure_t"]:
                lead = {k: r.get(f"{k}_lead_s") for k in ("warning", "classic_alarm")}
                print(
                    f"   lead time before failure: AI warning {hms(lead['warning'])} vs "
                    f"classic alarm {hms(lead['classic_alarm'])}"
                )
            print(
                f"   diagnosis at warning: {r.get('diagnosis_at_warning')} "
                f"(p={r.get('diagnosis_p_at_warning')}), final: {r.get('diagnosis_final')} "
                f"(p={r.get('diagnosis_p_final')})"
            )
            if "first_prognosis_t" in r:
                lo, hi = r["first_prognosis_interval"]
                print(
                    f"   first prognosis at {hms(r['first_prognosis_t'])}: failure at "
                    f"{hms(r['first_prognosis_fail_t'])} [{hms(lo)} - {hms(hi)}] "
                    f"error {r['first_prognosis_ttf_error_pct']}% of remaining, "
                    f"covers truth: {r['first_prognosis_covers_truth']}"
                )
                print(
                    f"   all {r['prognosis_laps']} prognoses: mean abs error "
                    f"{r['prognosis_mean_abs_error_pct']}% of remaining time, interval covers "
                    f"truth {100 * r['prognosis_interval_coverage']:.0f}% of the time"
                )
        print()


if __name__ == "__main__":
    main()

"""Combined decision: car health (predictive maintenance) and race strategy in one cost model.

For every pit option the strategy engine simulated (stay out to the end of the energy window,
or box in k laps), the expected outcome in seconds is

    expected = strategy gain vs the plan  (Monte Carlo, Phase 4)
             - repair time                (if the car needs a repair at that stop)
             - P(failure before that stop) x cost of the failure

with the failure-time distribution taken from the predictive-maintenance prognosis (Phase 3).
"No repair at all" is an option too: it wins only when the failure is predicted after the
finish. Without a technical problem the decision is exactly the strategy recommendation.

Inputs are the public health and strategy assessments at time t, so the decision uses no
hidden fault truth and no future data. It is a proposal: a human approves or rejects it.
"""

from __future__ import annotations

import math

from app.decision.costs import (
    FAULT_COSTS,
    INSPECT_S,
    SENSOR_CHECK_S,
    FaultCost,
    assumptions_text,
)
from app.sim.faults import FAULT_TYPES

GAIN_MIN_S = 3.0  # same thresholds as the strategy engine
CONFIDENCE_MIN = 0.6
INTERVAL_Z = 1.645  # predicted failure range treated as a 90% interval
MIN_SD_S = 60.0
DEFAULT_SPEED_FACTOR = {"SC": 0.488, "FCY": 0.65}


def race_clock(t: float | None) -> str:
    if t is None:
        return "-"
    s = int(round(t))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def pct(p: float) -> str:
    """Probabilities as text: tiny but non-zero risks are not shown as 0.0%."""
    if 0 < p < 0.001:
        return "<0.1%"
    return f"{p:.1%}" if p < 0.1 else f"{p:.0%}"


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class FailureDistribution:
    """Failure time from the prognosis (median, 5% low, 95% high), conditional on the
    car still running at time `now`, scaled by the probability that the diagnosis is right."""

    def __init__(self, t_fail: float, low: float, high: float, p_fault: float, now: float):
        self.t_fail = t_fail
        self.sd_lo = max((t_fail - low) / INTERVAL_Z, MIN_SD_S)
        self.sd_hi = max((high - t_fail) / INTERVAL_Z, MIN_SD_S)
        self.p_fault = min(max(p_fault, 0.0), 1.0)
        self.now = now
        self._f_now = self._cdf(now)

    def _cdf(self, x: float) -> float:
        # two half-normals joined at the median t_fail: `low` is the 5% and `high` the 95%
        # quantile, so an asymmetric range keeps its shape and the best estimate stays the median
        sd = self.sd_lo if x <= self.t_fail else self.sd_hi
        return _phi((x - self.t_fail) / sd)

    def p_before(self, x: float | None) -> float:
        if x is None or x <= self.now:
            return 0.0
        survive = 1.0 - self._f_now
        if survive < 1e-9:  # predicted failure already overdue: it can happen any moment
            return self.p_fault
        p = (self._cdf(x) - self._f_now) / survive
        return float(min(max(p, 0.0), 1.0) * self.p_fault)


# ---------------------------------------------------------------- technical issue
def classify_issue(health: dict | None) -> dict:
    """What, if anything, the car's health asks for. Kinds:
    none | watch | failure (prognosis available) | failure_pending (no prognosis yet)
    | sensor (suspected sensor fault) | unknown (anomaly no known fault explains)."""
    if not health or health.get("car_failed"):
        return {"kind": "none", "status": (health or {}).get("status", "ok")}
    status = health.get("status", "ok")
    base = {"status": status, "score": health.get("anomaly", {}).get("score")}
    if status == "ok":
        return {"kind": "none", **base}
    if status == "watch":
        return {"kind": "watch", **base}
    diag = health.get("diagnosis") or []
    unknown = float(health.get("unknown_probability") or 0.0)
    top = diag[0] if diag else None
    if top is None or unknown >= top["probability"]:
        return {"kind": "unknown", "unknown_probability": unknown, **base}
    info = {
        "fault": top["fault"],
        "component": top.get("component"),
        "failure_mode": top.get("failure_mode"),
        "probability": top["probability"],
        **base,
    }
    spec = FAULT_TYPES.get(top["fault"])
    causes_failure = top.get("causes_failure", spec.causes_failure if spec else True)
    if not causes_failure:
        return {"kind": "sensor", **info}
    prog = health.get("prognosis")
    if prog and prog.get("fault") == top["fault"]:
        return {
            "kind": "failure",
            **info,
            "predicted_failure_t": prog["predicted_failure_t"],
            "predicted_failure_low_t": prog["predicted_failure_low_t"],
            "predicted_failure_high_t": prog["predicted_failure_high_t"],
        }
    return {"kind": "failure_pending", **info}


def _fault_cost(fault: str | None) -> FaultCost:
    if fault in FAULT_COSTS:
        return FAULT_COSTS[fault]
    # a failure-causing fault without an entry: assume the worst (retirement) and a
    # generic garage repair
    return FaultCost(fault or "unknown", "repair the affected component", 600.0, "dnf", 0.0)


# ------------------------------------------------------------------------ timing
def _focus_progress(strategy: dict) -> float:
    focus = strategy["focus"]["car"]
    for r in strategy.get("rivals", []):
        if r["car"] == focus and r.get("progress") is not None:
            return float(r["progress"])
    return float(strategy["focus"].get("laps", 0)) + 0.5


def stop_time(strategy: dict, box_lap: int, speed_factor: dict[str, float]) -> float:
    """Estimated race time at which we enter the pits at the end of `box_lap`: the rest of the
    current lap at the current flag's speed, the following laps at our green pace."""
    t0 = float(strategy["as_of_t"])
    pace = float(strategy["focus"].get("pace_s") or strategy["situation"]["class_green_lap_s"])
    kind = strategy["situation"]["flag_kind"]
    prog = _focus_progress(strategy)
    rem = max(box_lap - prog, 0.0)
    this_lap = min(rem, math.ceil(prog) - prog if prog % 1 else 1.0)
    slow = pace / speed_factor.get(kind, 1.0) if kind in speed_factor else pace
    return t0 + this_lap * slow + (rem - this_lap) * pace


# ------------------------------------------------------------------------ decide
def decide(
    health: dict | None,
    strategy: dict,
    t: float,
    scheduled_end_s: float,
    speed_factor: dict[str, float] | None = None,
) -> dict:
    sf = speed_factor or DEFAULT_SPEED_FACTOR
    issue = classify_issue(health)
    srec = strategy["recommendation"]
    base = {
        "t": t,
        "as_of_t": t,
        "strategy_as_of_t": strategy.get("as_of_t"),
        "technical": issue,
        "strategy": {
            "action": srec["action"],
            "option_id": srec.get("option_id"),
            "headline": srec["headline"],
            "confidence": srec.get("confidence"),
        },
        "assumptions": assumptions_text(),
        "advisory": "Proposal only - the race engineer approves or rejects it.",
    }
    focus = strategy["focus"]

    # --- nothing left to decide on track (retired, in the pit lane, last minutes) ----------
    if srec["action"] == "NONE" or not strategy.get("options"):
        repair = None
        headline = srec["headline"]
        reasons = []
        if focus.get("status") == "in_pit" and issue["kind"] in (
            "failure",
            "failure_pending",
            "unknown",
            "sensor",
        ):
            repair = _repair_item(issue, at="this stop", lap=focus.get("laps"))
            headline = f"In the pit lane: {repair['label']} during this stop" + (
                f" (+{repair['extra_s']:.0f}s)." if repair["extra_s"] else "."
            )
            reasons.append(_technical_reason(issue, t))
        return _finish(
            base, "NONE", None, repair, headline, reasons, [], agrees=True, chosen_id=None
        )

    plan = strategy["options"][0]
    next_lap = int(focus["laps"]) + 1
    plan_lap = int(plan["box_lap"])

    # --- no technical reason to deviate: the strategy call stands ----------------------
    if issue["kind"] in ("none", "watch", "sensor"):
        repair = None
        reasons = []
        if issue["kind"] == "watch":
            reasons.append(
                f"Predictive maintenance: WATCH (anomaly score {issue['score']:.0f}) - "
                "something is drifting but nothing is conclusive yet; no action."
            )
        if issue["kind"] == "sensor":
            repair = _repair_item(issue, at=f"lap {plan_lap}", lap=plan_lap)
            reasons.append(_technical_reason(issue, t))
        rows = [_strategy_row(o, strategy, sf) for o in strategy["options"]]
        chosen = srec.get("option_id") or "plan"
        box_lap = next((o["box_lap"] for o in strategy["options"] if o["id"] == chosen), None)
        reasons.append(f"Strategy: {srec['headline']}")
        reasons += srec.get("reasons", [])[:4]
        return _finish(
            base,
            srec["action"],
            box_lap,
            repair,
            srec["headline"],
            reasons,
            rows,
            agrees=True,
            chosen_id=chosen,
            confidence=srec.get("confidence"),
        )

    # --- unknown anomaly / failure without a time estimate: fix it at the planned stop -----
    if issue["kind"] in ("unknown", "failure_pending"):
        crit = issue["status"] == "critical"
        lap = next_lap if crit else plan_lap
        repair = _repair_item(issue, at="this lap" if lap == next_lap else f"lap {lap}", lap=lap)
        action = "BOX_NOW" if lap == next_lap else "STAY_OUT"
        when = "this lap" if lap == next_lap else f"at the planned stop (lap {lap})"
        headline = (
            f"{'Box this lap' if action == 'BOX_NOW' else 'Stay out'}: {repair['label']} {when}"
            + (f" (+{repair['extra_s']:.0f}s)." if repair["extra_s"] else ".")
        )
        reasons = [
            _technical_reason(issue, t),
            "No failure-time estimate yet, so the planned stop is used unless the status "
            "turns critical.",
            f"Strategy: {srec['headline']}",
        ]
        rows = [_strategy_row(o, strategy, sf) for o in strategy["options"]]
        chosen = "box_0" if action == "BOX_NOW" and plan_lap != next_lap else "plan"
        return _finish(
            base,
            action,
            lap,
            repair,
            headline,
            reasons,
            rows,
            agrees=action == srec["action"],
            chosen_id=chosen,
        )

    # --- failure predicted: cost model over the pit options ------------------------------
    cost = _fault_cost(issue["fault"])
    dist = FailureDistribution(
        issue["predicted_failure_t"],
        issue["predicted_failure_low_t"],
        issue["predicted_failure_high_t"],
        issue["probability"],
        now=t,
    )
    fail_cost = cost.cost_of_failure_s()
    rows = []
    for o in strategy["options"]:
        r = _strategy_row(o, strategy, sf)
        p = dist.p_before(r["stop_t"])
        r.update(
            repair_s=cost.repair_s,
            p_fail_before_stop=round(p, 4),
            risk_s=round(p * fail_cost, 1),
        )
        r["expected_s"] = round(r["strategy_delta_s"] - cost.repair_s - r["risk_s"], 1)
        rows.append(r)
    p_end = dist.p_before(scheduled_end_s)
    no_repair = {
        "id": "no_repair",
        "label": f"Stay out, no repair (box lap {plan_lap})",
        "box_lap": plan_lap,
        "stop_t": None,
        "strategy_delta_s": 0.0,
        "strategy_p10_s": 0.0,
        "strategy_p90_s": 0.0,
        "p_better": None,
        "repair_s": 0.0,
        "p_fail_before_stop": round(p_end, 4),
        "risk_s": round(p_end * fail_cost, 1),
    }
    no_repair["expected_s"] = round(-no_repair["risk_s"], 1)
    plan_row = rows[0]

    def worth_switching(r: dict) -> bool:
        gain = r["expected_s"] - plan_row["expected_s"]
        risk_gain = plan_row["risk_s"] - r["risk_s"]
        return gain >= GAIN_MIN_S and (
            risk_gain >= GAIN_MIN_S or (r.get("p_better") or 0) >= CONFIDENCE_MIN
        )

    switch = [r for r in rows[1:] if worth_switching(r)]
    chosen = max(switch, key=lambda r: r["expected_s"]) if switch else plan_row
    if no_repair["expected_s"] > chosen["expected_s"]:
        chosen = no_repair
    rows.append(no_repair)

    if chosen is no_repair:
        # the failure is not expected before the finish: race on, strategy decides
        sopt = srec.get("option_id") or "plan"
        box_lap = next((o["box_lap"] for o in strategy["options"] if o["id"] == sopt), plan_lap)
        reasons = [
            _technical_reason(issue, t),
            f"Failure before the finish: {pct(p_end)} - a repair "
            f"(+{cost.repair_s:.0f}s) costs more than the risk ({no_repair['risk_s']:.0f}s).",
            f"Strategy: {srec['headline']}",
        ]
        return _finish(
            base,
            srec["action"],
            box_lap,
            None,
            f"No repair needed before the finish. {srec['headline']}",
            reasons,
            rows,
            agrees=True,
            chosen_id="no_repair",
        )

    lap = int(chosen["box_lap"])
    if lap == next_lap:
        action, when = "BOX_NOW", "this lap"
    elif chosen is plan_row:
        at = race_clock(chosen["stop_t"])
        action, when = "STAY_OUT", f"at the planned stop (lap {lap}, ~{at})"
    else:
        action, when = "BOX_EARLY", f"on lap {lap} (~{race_clock(chosen['stop_t'])})"
    repair = _repair_item(issue, at="this lap" if lap == next_lap else f"lap {lap}", lap=lap)
    verb = {"BOX_NOW": "Box this lap", "BOX_EARLY": "Box early", "STAY_OUT": "Stay out"}[action]
    headline = (
        f"{verb}: {repair['label']} {when}"
        + (f" (+{repair['extra_s']:.0f}s)." if repair["extra_s"] else ".")
        + f" Risk of failing first: {pct(chosen['p_fail_before_stop'])}."
    )
    reasons = [_technical_reason(issue, t)]
    if chosen is not plan_row:
        reasons.append(
            f"Waiting for the planned stop (lap {plan_lap}, ~{race_clock(plan_row['stop_t'])}) "
            f"has a {pct(plan_row['p_fail_before_stop'])} chance of "
            f"{issue['failure_mode'].lower()} first - expected cost "
            f"{plan_row['risk_s']:.0f}s of risk vs "
            f"{chosen['risk_s']:.0f}s for this call."
        )
    else:
        early = rows[1] if len(rows) > 2 else None
        reasons.append(
            f"The planned stop comes before the predicted failure: "
            f"{pct(plan_row['p_fail_before_stop'])} risk of failing first"
            + (
                f"; boxing this lap instead would cost {-early['strategy_delta_s']:.0f}s "
                "of race time."
                if early is not None and early["id"] == "box_0" and early["strategy_delta_s"] < 0
                else "."
            )
        )
    reasons.append(
        f"Without a repair: {pct(p_end)} chance of {issue['failure_mode'].lower()} before the "
        f"finish ({'retirement' if cost.failure == 'dnf' else f'~{fail_cost:.0f}s lost'})."
    )
    reasons.append(
        f"Expected cost of this call: strategy {chosen['strategy_delta_s']:+.0f}s, repair "
        f"{-cost.repair_s:+.0f}s, risk {-chosen['risk_s']:+.0f}s."
    )
    agrees = action == srec["action"]
    reasons.append(
        f"Strategy alone: {srec['headline']}"
        if agrees
        else f"This overrides the strategy-only call ({srec['action'].replace('_', ' ')}) "
        f"because of the failure risk. Strategy alone: {srec['headline']}"
    )
    return _finish(
        base, action, lap, repair, headline, reasons, rows, agrees=agrees, chosen_id=chosen["id"]
    )


# ----------------------------------------------------------------------- helpers
def _strategy_row(o: dict, strategy: dict, sf: dict[str, float]) -> dict:
    d = o["delta_s"]
    return {
        "id": o["id"],
        "label": o["label"],
        "box_lap": o["box_lap"],
        "stop_t": round(stop_time(strategy, int(o["box_lap"]), sf), 1),
        "strategy_delta_s": round(float(d["mean"]), 1),
        "strategy_p10_s": round(float(d["p10"]), 1),
        "strategy_p90_s": round(float(d["p90"]), 1),
        "p_better": None if o["id"] == "plan" else o.get("p_better"),
        "repair_s": 0.0,
        "p_fail_before_stop": 0.0,
        "risk_s": 0.0,
        "expected_s": round(float(d["mean"]), 1),
    }


def _repair_item(issue: dict, at: str, lap: int | None) -> dict:
    kind = issue["kind"]
    if kind == "sensor":
        label = f"check the {(issue.get('component') or 'suspect').replace('_', ' ')}"
        return {
            "kind": "sensor_check",
            "fault": issue["fault"],
            "component": issue.get("component"),
            "label": label,
            "extra_s": SENSOR_CHECK_S,
            "at": at,
            "lap": lap,
        }
    if kind == "unknown":
        return {
            "kind": "inspect",
            "fault": None,
            "component": None,
            "label": "inspect the car (anomaly not explained by a known fault)",
            "extra_s": INSPECT_S,
            "at": at,
            "lap": lap,
        }
    cost = _fault_cost(issue.get("fault"))
    return {
        "kind": "repair",
        "fault": issue.get("fault"),
        "component": issue.get("component"),
        "label": cost.repair,
        "extra_s": cost.repair_s,
        "at": at,
        "lap": lap,
    }


def _technical_reason(issue: dict, t: float) -> str:
    kind = issue["kind"]
    status = issue["status"].upper()
    if kind == "unknown":
        return (
            f"Predictive maintenance: {status}, but no known fault explains it "
            f"(unknown {issue.get('unknown_probability', 0):.0%})."
        )
    name = issue["fault"].replace("_", " ")
    head = f"Predictive maintenance: {status} - {name} ({issue['probability']:.0%})"
    if kind == "sensor":
        return (
            head + ". Only one sensor disagrees with the physics of the others: treated as a "
            "sensor fault, not a reason to pit."
        )
    if kind == "failure_pending":
        return head + f": {issue['failure_mode'].lower()} possible; time not yet estimated."
    tf = issue["predicted_failure_t"]
    return (
        head + f": {issue['failure_mode'].lower()} predicted ~{race_clock(tf)} "
        f"(range {race_clock(issue['predicted_failure_low_t'])}-"
        f"{race_clock(issue['predicted_failure_high_t'])}, in ~{max(tf - t, 0) / 60:.0f} min)."
    )


def decision_key(action: str, box_lap: int | None, repair: dict | None) -> str:
    """Identifies a call for approval. Staying out on the plan does not depend on the exact
    planned lap (it moves by a lap as the energy estimate updates)."""
    lap = "-" if action in ("STAY_OUT", "NONE") or box_lap is None else str(box_lap)
    what = "-" if repair is None else f"{repair['kind']}:{repair['fault'] or '-'}"
    return f"{action}|{lap}|{what}"


def _finish(
    base: dict,
    action: str,
    box_lap: int | None,
    repair: dict | None,
    headline: str,
    reasons: list[str],
    rows: list[dict],
    agrees: bool,
    chosen_id: str | None,
    confidence: float | None = None,
) -> dict:
    driver = (
        "technical"
        if base["technical"]["kind"] in ("failure", "failure_pending", "unknown")
        else "strategy"
    )
    return {
        **base,
        "key": decision_key(action, box_lap, repair),
        "action": action,
        "box_lap": box_lap,
        "repair": repair,
        "headline": headline,
        "reasons": reasons,
        "options": rows,
        "chosen_option": chosen_id,
        "confidence": confidence,
        "driver": driver,
        "agrees_with_strategy": agrees,
        "requires_approval": action in ("BOX_NOW", "BOX_EARLY") or repair is not None,
    }

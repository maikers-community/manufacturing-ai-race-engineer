"""Combined decision engine on synthetic health / strategy assessments (no data needed)."""

import pytest

from app.decision.costs import DNF_COST_S, FAULT_COSTS, INSPECT_S
from app.decision.engine import (
    FailureDistribution,
    classify_issue,
    decide,
    decision_key,
    pct,
    stop_time,
)
from app.decision.log import DecisionLog, StaleDecision

T = 10_000.0
END = 86_400.0
PACE = 210.0


def option(oid: str, box_lap: int, mean: float, p_better: float = 0.0) -> dict:
    return {
        "id": oid,
        "label": oid,
        "box_lap": box_lap,
        "delta_s": {"mean": mean, "p10": mean - 20, "p50": mean, "p90": mean + 20},
        "p_better": p_better,
    }


def strategy(
    action: str = "STAY_OUT",
    option_id: str = "plan",
    laps: int = 50,
    progress: float = 50.5,
    window: int = 8,
    flag_kind: str = "green",
    deltas: list[float] | None = None,
    status: str = "running",
) -> dict:
    """Plan = box at lap laps+1+window; box_k = box in k laps (lap laps+1+k)."""
    nxt = laps + 1
    deltas = deltas if deltas is not None else [-40.0 + 4 * k for k in range(window)]
    options = [option("plan", nxt + window, 0.0)]
    options += [option(f"box_{k}", nxt + k, deltas[k]) for k in range(window)]
    if action == "NONE":
        options = []
    return {
        "t": T,
        "as_of_t": T,
        "situation": {"flag_kind": flag_kind, "class_green_lap_s": PACE},
        "focus": {"car": "6", "status": status, "laps": laps, "pace_s": PACE},
        "rivals": [{"car": "6", "progress": progress}, {"car": "7", "progress": 50.9}],
        "options": options,
        "recommendation": {
            "action": action,
            "option_id": option_id if action != "NONE" else None,
            "headline": f"strategy says {action}",
            "confidence": 0.8,
            "reasons": ["r1", "r2"],
        },
    }


def health(
    status: str = "warning",
    fault: str = "cooling_leak",
    prob: float = 0.99,
    t_fail: float | None = None,
    half: float = 600.0,
    causes_failure: bool = True,
    unknown: float = 0.0,
) -> dict:
    h = {
        "status": status,
        "car_failed": False,
        "anomaly": {"score": 1234.0},
        "diagnosis": [
            {
                "fault": fault,
                "component": "cooling_system",
                "failure_mode": "Engine overheat - car stops on track",
                "causes_failure": causes_failure,
                "probability": prob,
            }
        ]
        if status in ("warning", "critical")
        else [],
        "unknown_probability": unknown,
        "prognosis": None,
    }
    if t_fail is not None:
        h["prognosis"] = {
            "fault": fault,
            "predicted_failure_t": t_fail,
            "predicted_failure_low_t": t_fail - half,
            "predicted_failure_high_t": t_fail + half,
        }
    return h


def plan_stop_t(s: dict) -> float:
    return stop_time(s, s["options"][0]["box_lap"], {})


# ------------------------------------------------------------- failure distribution
def test_failure_distribution_is_a_conditional_cdf():
    d = FailureDistribution(T + 3600, T + 3000, T + 4800, p_fault=1.0, now=T)
    ps = [d.p_before(T + x) for x in (0, 1800, 3000, 3600, 4800, 20_000)]
    assert ps == sorted(ps) and ps[0] == 0.0
    assert d.p_before(T + 3600) == pytest.approx(0.5, abs=0.02)  # median stays the median
    assert d.p_before(T + 3000) == pytest.approx(0.05, abs=0.02)  # low end of a 90% range
    assert d.p_before(T + 20_000) == pytest.approx(1.0, abs=1e-3)
    # scaled by the probability that the diagnosis is right
    d2 = FailureDistribution(T + 3600, T + 3000, T + 4800, p_fault=0.5, now=T)
    assert d2.p_before(T + 20_000) == pytest.approx(0.5, abs=1e-3)
    # predicted time already passed and the car still runs: it can fail at any moment
    d3 = FailureDistribution(T - 3600, T - 3700, T - 3500, p_fault=0.9, now=T)
    assert d3.p_before(T + 1) == pytest.approx(0.9)


def test_stop_time_uses_neutralised_speed_for_the_current_lap():
    s = strategy(progress=50.5)
    green = stop_time(s, 52, {"SC": 0.5})
    assert green == pytest.approx(T + 1.5 * PACE)
    s_sc = strategy(progress=50.5, flag_kind="SC")
    assert stop_time(s_sc, 52, {"SC": 0.5}) == pytest.approx(T + 0.5 * PACE / 0.5 + PACE)


def test_pct_never_shows_a_small_risk_as_zero():
    assert pct(0.0) == "0.0%" and pct(0.0004) == "<0.1%" and pct(0.034) == "3.4%"
    assert pct(0.56) == "56%"


# -------------------------------------------------------------------- no issue
@pytest.mark.parametrize("action,option_id", [("STAY_OUT", "plan"), ("BOX_NOW", "box_0")])
def test_without_a_technical_issue_the_strategy_call_stands(action, option_id):
    s = strategy(action=action, option_id=option_id)
    for h in (None, health(status="ok"), health(status="watch")):
        d = decide(h, s, T, END)
        assert d["action"] == action and d["chosen_option"] == option_id
        assert d["repair"] is None and d["agrees_with_strategy"]
        assert d["driver"] == "strategy"
        assert d["requires_approval"] == (action != "STAY_OUT")
        assert all(o["risk_s"] == 0 for o in d["options"])
    watch = decide(health(status="watch"), s, T, END)
    assert any("WATCH" in r for r in watch["reasons"])


# --------------------------------------------------------------- failure risk
def test_failure_well_after_the_planned_stop_repairs_at_that_stop():
    s = strategy()
    d = decide(health(t_fail=T + 3 * 3600), s, T, END)
    assert d["action"] == "STAY_OUT" and d["driver"] == "technical"
    assert d["repair"]["kind"] == "repair" and d["repair"]["fault"] == "cooling_leak"
    assert d["repair"]["lap"] == s["options"][0]["box_lap"]
    assert d["repair"]["extra_s"] == FAULT_COSTS["cooling_leak"].repair_s
    assert d["agrees_with_strategy"] and d["requires_approval"]
    plan = next(o for o in d["options"] if o["id"] == "plan")
    assert plan["p_fail_before_stop"] < 1e-3
    no_rep = next(o for o in d["options"] if o["id"] == "no_repair")
    assert no_rep["p_fail_before_stop"] > 0.95 and no_rep["risk_s"] > 0.9 * DNF_COST_S


def test_failure_before_the_planned_stop_boxes_early_and_overrides_strategy():
    s = strategy()
    t_plan = plan_stop_t(s)
    d = decide(health(status="critical", t_fail=t_plan - 900, half=300), s, T, END)
    assert d["action"] in ("BOX_EARLY", "BOX_NOW")
    assert d["repair"]["kind"] == "repair" and d["box_lap"] < s["options"][0]["box_lap"]
    assert not d["agrees_with_strategy"]
    chosen = next(o for o in d["options"] if o["id"] == d["chosen_option"])
    plan = next(o for o in d["options"] if o["id"] == "plan")
    assert chosen["risk_s"] < plan["risk_s"] and chosen["expected_s"] > plan["expected_s"]
    assert chosen["stop_t"] < t_plan - 900
    # it chooses the latest stop that is still safe, not simply "now"
    assert chosen["p_fail_before_stop"] < 0.01
    assert any("overrides the strategy-only call" in r for r in d["reasons"])


def test_imminent_failure_boxes_this_lap():
    d = decide(health(status="critical", t_fail=T + 400, half=240), strategy(), T, END)
    assert d["action"] == "BOX_NOW" and d["box_lap"] == 51
    assert d["key"] == "BOX_NOW|51|repair:cooling_leak"


def test_failure_after_the_finish_needs_no_repair():
    s = strategy()
    h = health(fault="hybrid_battery_overheat", t_fail=END + 5 * 3600, half=1800)
    d = decide(h, s, T, END)
    assert d["chosen_option"] == "no_repair" and d["repair"] is None
    assert d["action"] == "STAY_OUT"


def test_energy_window_ending_this_lap_with_a_fault_is_box_now():
    s = strategy(window=0)
    d = decide(health(t_fail=T + 5 * 3600), s, T, END)
    assert d["action"] == "BOX_NOW" and d["repair"]["at"] == "this lap"


# ------------------------------------------------------- sensor / unknown / pending
def test_sensor_fault_never_causes_a_stop():
    s = strategy()
    h = health(fault="sensor_drift_coolant", causes_failure=False)
    assert classify_issue(h)["kind"] == "sensor"
    d = decide(h, s, T, END)
    assert d["action"] == "STAY_OUT" and d["agrees_with_strategy"]
    assert d["repair"]["kind"] == "sensor_check" and d["repair"]["extra_s"] == 0
    assert d["driver"] == "strategy"
    assert any("sensor fault" in r for r in d["reasons"])


def test_unknown_anomaly_is_inspected_at_the_planned_stop():
    s = strategy()
    d = decide(health(prob=0.3, unknown=0.6), s, T, END)
    assert d["action"] == "STAY_OUT" and d["repair"]["kind"] == "inspect"
    assert d["repair"]["extra_s"] == INSPECT_S and d["repair"]["lap"] == s["options"][0]["box_lap"]
    crit = decide(health(status="critical", prob=0.3, unknown=0.6), s, T, END)
    assert crit["action"] == "BOX_NOW" and crit["box_lap"] == 51


def test_failure_without_prognosis_waits_for_the_planned_stop():
    d = decide(health(t_fail=None), strategy(), T, END)
    assert classify_issue(health(t_fail=None))["kind"] == "failure_pending"
    assert d["action"] == "STAY_OUT" and d["repair"]["kind"] == "repair"


# ------------------------------------------------------------- nothing to decide
def test_in_pit_lane_repairs_during_this_stop():
    s = strategy(action="NONE", status="in_pit")
    d = decide(health(t_fail=T + 3600), s, T, END)
    assert d["action"] == "NONE" and d["repair"]["at"] == "this stop"
    assert "In the pit lane" in d["headline"] and d["requires_approval"]
    assert decide(None, s, T, END)["repair"] is None


def test_retired_car_has_nothing_to_decide():
    s = strategy(action="NONE", status="retired")
    h = {**health(t_fail=T - 10), "car_failed": True}
    d = decide(h, s, T, END)
    assert d["action"] == "NONE" and d["repair"] is None and not d["requires_approval"]


def test_decision_key_ignores_the_planned_lap_when_staying_out():
    rep = {"kind": "repair", "fault": "cooling_leak"}
    assert decision_key("STAY_OUT", 60, rep) == decision_key("STAY_OUT", 61, rep)
    assert decision_key("BOX_EARLY", 55, rep) != decision_key("BOX_EARLY", 56, rep)
    assert decision_key("STAY_OUT", 60, None) == "STAY_OUT|-|-"


# ------------------------------------------------------------------- approval log
def test_decision_log_records_verdicts_and_rejects_stale_ones():
    log = DecisionLog()
    d = decide(health(t_fail=T + 3 * 3600), strategy(), T, END)
    e = log.record(d, d["key"], "approved", note="  agreed with the crew  ")
    assert e["verdict"] == "approved" and e["note"] == "agreed with the crew"
    assert e["t"] == T and e["repair"]["fault"] == "cooling_leak"
    with pytest.raises(StaleDecision):
        log.record(d, "BOX_NOW|51|-", "approved")
    plain = decide(None, strategy(), T, END)  # stay out, nothing changes: nothing to approve
    with pytest.raises(ValueError):
        log.record(plain, plain["key"], "approved")
    later = {**d, "t": T + 600}
    log.record(later, d["key"], "rejected")
    assert log.latest_for(d["key"])["verdict"] == "rejected"
    # after rewinding to before the second verdict, only the first one is visible
    assert log.latest_for(d["key"], until_t=T + 1)["verdict"] == "approved"
    assert [x["id"] for x in log.entries(until_t=T + 1)] == [1]

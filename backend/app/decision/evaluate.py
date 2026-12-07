"""Back-test of the combined decision on every scenario (real Le Mans 2024 timing).

Protocol ("follow the calls"): replay the race lap by lap, a few seconds after our car crosses
the line, and ask for the combined call - built only from information available then. If we
did what it said:
  * a repair happens when the call is "box this lap + repair" (at the end of that lap), or
    when the car makes a stop (planned by the real team) while the call says to repair at it;
  * the car is saved if that repair happens before the real (hidden) failure time.
The hidden fault truth is used here only to score the calls, never to make them.

For comparison: a team using classic threshold alarms only boxes after the first alarm.

Run:  uv run python -m app.decision.evaluate [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

from app.config import get_settings
from app.decision.engine import race_clock
from app.sim.engine import RaceSimulator
from app.sim.scenario import load_scenarios
from app.strategy.engine import StrategyEngine

LOOKBACK_S = 1800.0  # start this long before a fault's onset
NO_FAULT_WINDOW_S = 4 * 3600.0  # scenarios without a failure: how long to replay
STEP_AFTER_LINE_S = 20.0  # past the 10 s strategy cache bucket, car in the pit lane if it stopped


def _real_stop_laps(sim: RaceSimulator) -> set[int]:
    """Laps at whose end the real car entered the pits (pit time is booked on the next lap)."""
    return {ls.lap - 1 for ls in sim.car.lap_states if ls.pit_time > 0}


def evaluate_scenario(sim: RaceSimulator, samples: int) -> dict:
    sim._strategy = StrategyEngine(sim, samples=samples)
    sc = sim.scenario
    faults = sc.fault_instances()
    fail_t = sim.failure_time
    if faults:
        start = max(sc.start_at_s or 0.0, min(f.onset_s for f in faults) - LOOKBACK_S)
    else:
        start = sc.start_at_s or 0.0
    end = fail_t if fail_t is not None else min(start + NO_FAULT_WINDOW_S, sim.duration)
    if fail_t is None and faults:
        f = faults[0]
        end = min(f.onset_s + f.time_to_failure_s + 3600.0, sim.duration)
    real_stops = _real_stop_laps(sim)

    steps = [ls.end + STEP_AFTER_LINE_S for ls in sim.car.lap_states if start <= ls.end < end]
    calls = []
    first_repair_call = repair_t = repair_kind = None
    overrides = false_box = 0
    for t in steps:
        d = sim.decision(t)
        rep = d["repair"]
        is_repair = rep is not None and rep["kind"] == "repair"
        technical_box = d["driver"] == "technical" and d["action"] in ("BOX_NOW", "BOX_EARLY")
        if not d["agrees_with_strategy"]:
            overrides += 1
        if technical_box and fail_t is None:
            false_box += 1
        calls.append(
            {
                "t": round(t, 1),
                "clock": race_clock(t),
                "key": d["key"],
                "driver": d["driver"],
                "health": d["technical"]["status"],
            }
        )
        if is_repair and first_repair_call is None:
            first_repair_call = t
        if repair_t is None and is_repair:
            if d["action"] == "BOX_NOW":
                chosen = next(o for o in d["options"] if o["id"] == d["chosen_option"])
                repair_t = chosen["stop_t"]
                repair_kind = "team stop" if d["box_lap"] in real_stops else "extra stop"
            elif d["action"] == "NONE" and rep["at"] == "this stop":
                repair_t, repair_kind = t, "team stop"
        if repair_t is not None and fail_t is None:
            break  # nothing else to learn: the car was "repaired" (a false alarm)

    out = {
        "scenario": sc.id,
        "faults": [f.type for f in faults],
        "failure_t": fail_t,
        "steps": len(steps),
        "overrides_of_strategy": overrides,
        "false_technical_box_calls": false_box,
        "first_repair_call_t": first_repair_call,
        "repair_t": repair_t,
        "repair_kind": repair_kind,
    }
    if fail_t is not None:
        h = sim.health(fail_t - 1.0, history=False)
        classic = h["classic"]["first_alarm_t"]
        out.update(
            saved=repair_t is not None and repair_t < fail_t,
            margin_min=None if repair_t is None else round((fail_t - repair_t) / 60, 1),
            first_warning_t=(h.get("episode") or {}).get("first_warning_t"),
            classic_alarm_t=classic,
            classic_saved=classic is not None and classic + sim.track.ref_lap_time * 1.05 < fail_t,
        )
    else:
        out["saved"] = None
    out["calls"] = calls
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo samples (faster)")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)
    s = get_settings()
    scenarios = load_scenarios(s.scenarios_dir)
    samples = 60 if args.quick else 120
    results = []
    t0 = time.perf_counter()
    for sid in sorted(scenarios):
        sim = RaceSimulator(scenarios[sid], raw_dir=s.raw_dir)
        results.append(evaluate_scenario(sim, samples))
    if args.json:
        print(json.dumps(results, indent=1, default=str))
    print(f"\nCombined decision back-test ({samples} samples, {time.perf_counter() - t0:.0f}s)\n")
    hdr = (
        f"{'scenario':<26}{'failure':>10}{'1st repair call':>17}{'repair at':>11}"
        f"{'stop':>12}{'margin':>11}  {'saved':<6}{'classic alarm':>14}  {'classic saved':<14}"
        f"{'false box':>10}{'overrides':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        fail = race_clock(r["failure_t"]) if r["failure_t"] else "none"
        saved = "-" if r["saved"] is None else ("YES" if r["saved"] else "NO")
        cl = r.get("classic_alarm_t")
        print(
            f"{r['scenario']:<26}{fail:>10}{race_clock(r['first_repair_call_t']):>17}"
            f"{race_clock(r['repair_t']):>11}{r['repair_kind'] or '-':>12}"
            f"{'' if r.get('margin_min') is None else str(r['margin_min']) + ' min':>11}  "
            f"{saved:<6}{race_clock(cl) if cl else '-':>14}  "
            f"{'-' if r['failure_t'] is None else ('yes' if r.get('classic_saved') else 'no'):<14}"
            f"{r['false_technical_box_calls']:>10}{r['overrides_of_strategy']:>10}"
        )
    failing = [r for r in results if r["failure_t"] is not None]
    summary = {
        "failing_scenarios": len(failing),
        "saved": sum(1 for r in failing if r["saved"]),
        "extra_stops": sum(1 for r in failing if r["repair_kind"] == "extra stop"),
        "saved_by_classic_alarms": sum(1 for r in failing if r.get("classic_saved")),
        "false_technical_box_calls": sum(
            r["false_technical_box_calls"] for r in results if r["failure_t"] is None
        ),
    }
    print(
        f"\nSaved {summary['saved']}/{summary['failing_scenarios']} failing cars "
        f"({summary['extra_stops']} needed an extra stop); classic threshold alarms would "
        f"have saved {summary['saved_by_classic_alarms']}, boxing a lap after the alarm; "
        f"false technical box calls without a failure: {summary['false_technical_box_calls']}."
    )
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    main()

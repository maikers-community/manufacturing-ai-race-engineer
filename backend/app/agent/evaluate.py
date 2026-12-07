"""Run the live-agent smoke evaluation: `uv run python -m app.agent.evaluate`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.agent.engineer import EngineerError, answer_question
from app.api.session import SimulationSession
from app.config import get_settings
from app.sim.engine import RaceSimulator
from app.sim.scenario import load_scenarios

CASES_PATH = Path(__file__).with_name("eval_cases.json")


def score_case(case: dict, result: dict) -> dict:
    tools = set(result.get("tools_used", []))
    expected = set(case["expected_tools"])
    cited = any(f"[{source['id']}]" in result.get("answer", "") for source in result["sources"])
    checks = {
        "answered": bool(result.get("answer", "").strip()),
        "expected_tools": expected.issubset(tools),
        "cited_source": cited,
        "time_matched": result.get("as_of_seconds") == result.get("requested_time"),
    }
    return {
        "id": case["id"],
        "tools_used": sorted(tools),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate live OpenAI race engineer tool grounding."
    )
    parser.add_argument("--scenario", default="lm24-cooling-leak-sc")
    parser.add_argument(
        "--time", type=float, default=23_400, help="Replay time in seconds (default: 06:30:00)"
    )
    parser.add_argument("--limit", type=int, help="Run only the first N evaluation cases")
    args = parser.parse_args(argv)

    settings = get_settings()
    if not settings.openai_api_key:
        print(
            "Set OPENAI_API_KEY in backend/.env before running the live evaluation.",
            file=sys.stderr,
        )
        return 2
    scenarios = load_scenarios(settings.scenarios_dir)
    scenario = scenarios.get(args.scenario)
    if scenario is None:
        parser.error(f"Unknown scenario '{args.scenario}'. Choose from: {', '.join(scenarios)}")
    sim = RaceSimulator(scenario, raw_dir=settings.raw_dir)
    if not 0 <= args.time <= sim.duration:
        parser.error(f"--time must be between 0 and {sim.duration:.0f} seconds")
    session = SimulationSession(sim, start_at=args.time)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    results = []
    for case in cases:
        try:
            answer = answer_question(settings, session, args.time, case["question"])
        except EngineerError as exc:
            results.append({"id": case["id"], "passed": False, "error": str(exc)})
            continue
        results.append(score_case(case, {**answer, "requested_time": args.time}))
    report = {
        "model": settings.openai_model,
        "scenario": args.scenario,
        "as_of_seconds": args.time,
        "passed": sum(row.get("passed", False) for row in results),
        "total": len(results),
        "cases": results,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

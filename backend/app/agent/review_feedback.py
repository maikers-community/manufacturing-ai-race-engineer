"""Review locally collected ratings: `uv run python -m app.agent.review_feedback`."""

from __future__ import annotations

import json
from collections import Counter

from app.config import get_settings


def main() -> None:
    path = get_settings().data_dir / "agent-feedback.jsonl"
    if not path.exists():
        print("No engineer feedback yet. Rate answers in the dashboard first.")
        return
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    helpful = sum(row["rating"] == "helpful" for row in rows)
    unhelpful = len(rows) - helpful
    print(
        f"Engineer answer ratings: {len(rows)} total - {helpful} helpful - {unhelpful} not useful"
    )
    if rows:
        print(f"Helpfulness rate: {helpful / len(rows):.1%}")
    by_tool: Counter[str] = Counter()
    for row in rows:
        for tool in row.get("tools_used", []):
            by_tool[f"{tool}: {row['rating']}"] += 1
    if by_tool:
        print("Ratings by tool:")
        for label, count in sorted(by_tool.items()):
            print(f"  {label}: {count}")
    flagged = [row for row in rows if row["rating"] == "unhelpful"]
    if flagged:
        print("\nReview these answers:")
        for row in flagged:
            tools = ", ".join(row["tools_used"]) or "no tool"
            print(f"  {row['scenario_id']} at {row['t']:.1f}s - {tools}")
            print(f"    Q: {row['question']}\n    A: {row['answer'][:300]}")
            if row.get("comment"):
                print(f"    Feedback: {row['comment']}")


if __name__ == "__main__":
    main()

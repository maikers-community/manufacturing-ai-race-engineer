import json

import pytest

from app.agent.feedback import AgentFeedbackStore


def test_feedback_is_saved_once_and_summary_survives_restart(tmp_path):
    path = tmp_path / "agent-feedback.jsonl"
    store = AgentFeedbackStore(path)
    store.register(
        "answer-1",
        {"t": 125, "scenario_id": "mini-clean", "tools_used": ["get_race_state"]},
    )

    result = store.record("answer-1", "helpful", "Clear and grounded")

    assert result["comment"] == "Clear and grounded"
    assert json.loads(path.read_text(encoding="utf-8"))["rating"] == "helpful"
    assert store.summary() == {"total": 1, "helpful": 1, "unhelpful": 0, "helpfulness_rate": 1.0}
    with pytest.raises(ValueError, match="already recorded"):
        store.record("answer-1", "unhelpful")
    assert AgentFeedbackStore(path).summary()["total"] == 1


def test_feedback_requires_a_registered_answer(tmp_path):
    with pytest.raises(KeyError, match="no longer available"):
        AgentFeedbackStore(tmp_path / "feedback.jsonl").record("unknown", "helpful")

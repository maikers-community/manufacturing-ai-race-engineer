"""OpenAI orchestration, safe tools, and local history retrieval."""

from types import SimpleNamespace

import httpx
import pytest

from app.agent import history
from app.agent.engineer import EngineerError, answer_question
from app.agent.evaluate import score_case
from app.config import Settings


def openai_response(*items):
    return {"output": list(items)}


class MiniSim:
    focus_class = "HYPERCAR"
    race = SimpleNamespace(dataset=SimpleNamespace(name="Le Mans mini replay"))
    scenario = SimpleNamespace(id="mini-clean")

    def race_state(self, t):
        return {
            "focus": {
                "car": "6",
                "class": "HYPERCAR",
                "class_position": 2,
                "laps": 12,
                "status": "running",
            },
            "flag_name": "Green",
            "weather": {"raining": False},
            "standings": [
                {"car": "6", "class": "HYPERCAR", "class_position": 2, "laps": 12},
                {"car": "7", "class": "HYPERCAR", "class_position": 1, "laps": 12},
                {"car": "8", "class": "LMP2", "class_position": 1, "laps": 11},
            ],
        }

    def frame_at(self, t):
        return {"channels": {"coolant_temp_c": 91.2, "coolant_pressure_bar": 2.2}}


def stub_session():
    return SimpleNamespace(sim=MiniSim())


def test_history_retrieves_learned_priors_without_downloading_race_csvs(tmp_path):
    result = history.retrieve_history("2023 safety car pit stop loss", tmp_path)
    assert result["searched_documents"] >= 4
    assert result["notice"] is not None
    assert result["results"]
    assert any("Safety Car" in row["text"] for row in result["results"])
    assert all("source" in row and "id" in row for row in result["results"])


def test_history_ranks_matching_past_race_documents(monkeypatch, tmp_path):
    monkeypatch.setattr(
        history,
        "_past_race_docs",
        lambda _dataset, _raw: (
            {
                "id": "2023-pit-6",
                "source": "2023 Le Mans timing",
                "text": "Safety car pit stop for #6.",
            },
            {"id": "2023-weather", "source": "2023 Le Mans timing", "text": "Rain in the night."},
        ),
    )
    result = history.retrieve_history("safety car pit stop #6", tmp_path)
    assert result["results"][0]["id"] == "2023-pit-6"


def test_agent_evaluation_scores_tool_grounding_citations_and_snapshot_time():
    case = {"id": "live", "expected_tools": ["get_race_state"]}
    result = {
        "answer": "Car #6 is P2 [live:race_state]",
        "sources": [{"id": "live:race_state"}],
        "tools_used": ["get_race_state"],
        "as_of_seconds": 120,
        "requested_time": 120,
    }
    scored = score_case(case, result)
    assert scored["passed"]
    result["as_of_seconds"] = 121
    assert not score_case(case, result)["checks"]["time_matched"]


def test_openai_tool_loop_returns_cited_answer_and_keeps_key_in_header_only(tmp_path):
    seen = []

    def handler(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(
                200,
                json=openai_response(
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "get_race_state",
                        "arguments": "{}",
                    }
                ),
            )
        body = request.read().decode()
        assert '"function_call_output"' in body
        assert "91.2" in body
        return httpx.Response(
            200,
            json=openai_response(
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Car #6 is P2 in class on green. [live:race_state]",
                        }
                    ],
                }
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = answer_question(
        Settings(openai_api_key="test-key", openai_model="gpt-6-luna"),
        stub_session(),
        120.0,
        "How are we doing?",
        client=client,
    )
    assert len(seen) == 2
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert "test-key" not in str(seen[0].url)
    assert b'"model":"gpt-6-luna"' in seen[0].read()
    assert b"Current replay time: 00:02:00 (120.000 seconds)" in seen[0].read()
    assert "test-key" not in result["answer"]
    assert result["tools_used"] == ["get_race_state"]
    assert result["sources"] == [{"id": "live:race_state", "label": "Le Mans mini replay"}]
    assert result["as_of_seconds"] == 120.0
    client.close()


def test_tool_rejects_time_outside_the_users_replay_snapshot(tmp_path):
    def handler(request):
        if b"function_call_output" in request.read():
            return httpx.Response(
                200,
                json=openai_response(
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "The tool time was rejected."}],
                    }
                ),
            )
        return httpx.Response(
            200,
            json=openai_response(
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_race_state",
                    "arguments": '{"as_of_seconds":121}',
                }
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = answer_question(
        Settings(openai_api_key="test-key"),
        stub_session(),
        120,
        "What is the race state?",
        client=client,
    )
    assert result["answer"] == "The tool time was rejected."
    client.close()


def test_missing_key_and_rejected_key_are_reported_without_echoing_credentials():
    with pytest.raises(EngineerError, match="OPENAI_API_KEY"):
        answer_question(Settings(openai_api_key=None), stub_session(), 0, "What is happening?")

    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(403)))
    with pytest.raises(EngineerError, match="rejected the API key") as exc:
        answer_question(
            Settings(openai_api_key="test-key"),
            stub_session(),
            0,
            "What is happening?",
            client=client,
        )
    assert "test-key" not in str(exc.value)
    client.close()

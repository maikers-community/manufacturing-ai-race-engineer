import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(api_env):
    from app.api.main import app

    with TestClient(app) as c:
        yield c


def start(client, scenario="mini-clean", **kw):
    r = client.post("/api/session", json={"scenario_id": scenario, "autoplay": False, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_health_and_catalogs(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["datasets_ready"]["wec-2024-le-mans-race"] is True
    assert {s["id"] for s in client.get("/api/scenarios").json()} == {
        "mini-clean",
        "mini-cooling",
        "mini-drift",
    }
    chans = client.get("/api/channels").json()
    assert any(c["name"] == "coolant_temp_c" and c["alarm_high"] for c in chans)
    ds = client.get("/api/datasets").json()
    assert ds[0]["source_urls"][0].startswith("https://raw.githubusercontent.com/")
    assert len(client.get("/api/fault-types").json()) >= 5


def test_no_session_404(client):
    client.delete("/api/session")
    assert client.get("/api/session").status_code == 404
    assert client.get("/api/session/frame").status_code == 404


def test_start_unknown_scenario(client):
    assert client.post("/api/session", json={"scenario_id": "nope"}).status_code == 404


def test_start_and_query(client):
    s = start(client, "mini-cooling")
    assert s["t"] == 1000 and s["playing"] is False
    assert s["info"]["focus_car"]["car"] == "6"
    assert s["info"]["flag_periods"][0]["flag"] == "GF"

    f = client.get("/api/session/frame").json()
    assert f["t"] == 1000 and "coolant_temp_c" in f["channels"]
    f2 = client.get("/api/session/frame", params={"t": 3000}).json()
    assert f2["t"] == 3000
    assert client.get("/api/session/frame", params={"t": -1}).status_code == 422

    race = client.get("/api/session/race", params={"t": 1500}).json()
    assert race["focus"]["car"] == "6" and len(race["standings"]) == 3
    assert set(race["standings"][0]) >= {"position", "car", "laps", "gap_to_class_leader"}
    hyper = client.get("/api/session/race", params={"t": 1500, "class": "HYPERCAR"}).json()
    assert len(hyper["standings"]) == 2

    ev = client.get("/api/session/events", params={"t0": 0, "t1": 5000}).json()
    assert any(e["type"] == "pit_in" for e in ev)

    tel = client.get(
        "/api/session/telemetry",
        params={"t0": 1000, "t1": 1100, "dt": 10, "channels": "speed_kph,coolant_temp_c,bogus"},
    ).json()
    assert tel["columns"] == ["t", "lap", "status", "speed_kph", "coolant_temp_c"]
    assert len(tel["rows"]) == 11
    assert (
        client.get("/api/session/telemetry", params={"t0": 0, "t1": 6000, "dt": 0.5}).status_code
        == 422
    )

    truth = client.get("/api/session/truth", params={"t": 3000}).json()
    assert truth["faults"][0]["type"] == "cooling_leak" and truth["faults"][0]["active"]


def test_controls(client):
    start(client)
    assert (
        client.post("/api/session/control", json={"action": "seek", "value": 500}).json()["t"]
        == 500
    )
    r = client.post("/api/session/control", json={"action": "speed", "value": 60}).json()
    assert r["speed"] == 60
    assert client.post("/api/session/control", json={"action": "play"}).json()["playing"]
    assert not client.post("/api/session/control", json={"action": "pause"}).json()["playing"]
    assert (
        client.post("/api/session/control", json={"action": "speed", "value": 0}).status_code == 422
    )
    assert client.post("/api/session/control", json={"action": "seek"}).status_code == 422
    assert (
        client.post("/api/session/control", json={"action": "seek", "value": 1e9}).status_code
        == 422
    )
    assert client.post("/api/session/control", json={"action": "explode"}).status_code == 422


def test_websocket_stream(client):
    start(client, "mini-cooling", speed=600)
    client.post("/api/session/control", json={"action": "play"})
    with client.websocket_connect("/ws/stream?hz=20&truth=true") as ws:
        first = ws.receive_json()
        assert first["type"] == "session" and first["scenario_id"] == "mini-cooling"
        tick = ws.receive_json()
        assert tick["type"] == "tick"
        assert "channels" in tick["frame"] and "race" in tick and tick["truth"]
        ts = [tick["t"]]
        got_events = False
        for _ in range(15):
            m = ws.receive_json()
            ts.append(m["t"])
            got_events |= bool(m["events"])
        assert ts == sorted(ts) and ts[-1] > ts[0]  # time advances while playing


def test_websocket_idle_without_session(client):
    client.delete("/api/session")
    with client.websocket_connect("/ws/stream") as ws:
        assert ws.receive_json()["type"] == "idle"


def test_dataset_missing_gives_409(client, monkeypatch, tmp_path):
    from app.config import get_settings
    from app.sim import engine

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    engine._cached_race.cache_clear()
    from app.api.main import app

    app.state.settings = get_settings()
    r = client.post("/api/session", json={"scenario_id": "mini-clean"})
    assert r.status_code == 409 and "app.data.fetch" in r.json()["detail"]


def test_phase2_endpoints(client):
    start(client, "mini-cooling")
    tr = client.get("/api/session/track").json()
    assert tr["centerline"] and tr["labels"] and "OpenStreetMap" in tr["attribution"]

    laps = client.get("/api/session/laps", params={"t": 3000}).json()
    assert laps and all(lap["t_end"] <= 3000 for lap in laps)
    assert "coolant_temp_c" in laps[0]["channels"]

    lt = client.get("/api/session/laptimes", params={"t": 3000, "class": "HYPERCAR"}).json()
    assert set(lt["cars"]) == {"6", "7"}

    w = client.get("/api/session/weather", params={"t": 4000, "step_s": 120}).json()
    assert len(w["t"]) > 5
    assert client.get("/api/session/weather", params={"step_s": 1}).status_code == 422

    race = client.get("/api/session/race", params={"t": 1500}).json()
    assert all("track_distance_m" in s for s in race["standings"])


def test_pm_model_endpoint(client):
    m = client.get("/api/pm/model").json()
    assert m["trained_on"] == "wec-2023-le-mans-race"
    assert len(m["signals"]) == 22 and m["watch_threshold"] < m["alert_threshold"]
    cool = next(s for s in m["signatures"] if s["fault"] == "cooling_leak")
    assert cool["causes_failure"] is True
    assert cool["main_channels"][0]["channel"].startswith("coolant")


def test_session_health_endpoint(client):
    start(client, "mini-cooling")
    h = client.get("/api/session/health", params={"t": 3500}).json()
    assert h["status"] in ("warning", "critical")
    assert h["diagnosis"][0]["fault"] == "cooling_leak"
    assert h["prognosis"]["ttf_s"] > 0
    assert h["history"] and all(r["t"] <= 3500 for r in h["history"])
    assert h["classic"]["level"] in ("ok", "warn", "alarm")
    # default t = current replay time (1000: before any scored lap)
    h0 = client.get("/api/session/health", params={"history": False}).json()
    assert h0["status"] == "ok" and h0["history"] is None
    assert client.get("/api/session/health", params={"t": 1e9}).status_code == 422
    client.delete("/api/session")
    assert client.get("/api/session/health").status_code == 404


def test_strategy_priors_endpoint(client):
    p = client.get("/api/strategy/priors").json()
    assert p["trained_on"] == "wec-2023-le-mans-race" and p["class"] == "HYPERCAR"
    assert p["pit_loss"]["FCY"]["median_s"] < p["pit_loss"]["green"]["median_s"]
    assert p["neutralisations"]["SC"]["count"] >= 1
    assert "rain_slick_penalty" in p["assumptions"]


def test_session_strategy_endpoint(client):
    start(client, "mini-clean")
    a = client.get("/api/session/strategy", params={"t": 1500}).json()
    assert a["focus"]["car"] == "6" and a["options"][0]["id"] == "plan"
    assert a["recommendation"]["action"] in ("BOX_NOW", "BOX_EARLY", "STAY_OUT")
    assert {r["car"] for r in a["rivals"]} == {"6", "7"}
    assert a["situation"]["neutralisation"]["prob_within"]["1800"]["any"] > 0
    assert "_rates" not in a["situation"]["neutralisation"]
    assert client.get("/api/session/strategy", params={"t": 1e9}).status_code == 422
    client.delete("/api/session")
    assert client.get("/api/session/strategy").status_code == 404


def test_decision_costs_endpoint(client):
    c = client.get("/api/decision/costs").json()
    cool = next(f for f in c["faults"] if f["fault"] == "cooling_leak")
    assert cool["repair_s"] > 0 and cool["failure"] == "dnf"
    assert any("estimates" in a for a in c["assumptions"])


def test_session_decision_and_approval_flow(client):
    start(client, "mini-cooling")
    d = client.get("/api/session/decision", params={"t": 3100}).json()
    assert d["action"] == "BOX_NOW" and d["repair"]["fault"] == "cooling_leak"
    assert d["requires_approval"] and d["approval"] is None
    assert d["strategy"]["action"] in ("STAY_OUT", "BOX_NOW", "BOX_EARLY")

    # a verdict on a call the human was not shown (stale key) is refused, with the new call
    r = client.post(
        "/api/session/decisions", json={"key": "STAY_OUT|-|-", "verdict": "approved", "t": 3100}
    )
    assert r.status_code == 409 and r.json()["detail"]["decision"]["key"] == d["key"]

    r = client.post(
        "/api/session/decisions",
        json={"key": d["key"], "verdict": "approved", "note": "box, box", "t": 3100},
    )
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["verdict"] == "approved" and e["note"] == "box, box" and e["t"] == 3100

    d2 = client.get("/api/session/decision", params={"t": 3100}).json()
    assert d2["approval"]["id"] == e["id"]
    log = client.get("/api/session/decisions", params={"t": 3100}).json()
    assert [x["id"] for x in log] == [e["id"]]
    # rewound to before the verdict: it is not shown
    assert client.get("/api/session/decisions", params={"t": 3000}).json() == []

    # a plain "stay out" changes nothing: there is nothing to approve
    plain = client.get("/api/session/decision", params={"t": 1500}).json()
    assert not plain["requires_approval"]
    r = client.post(
        "/api/session/decisions", json={"key": plain["key"], "verdict": "approved", "t": 1500}
    )
    assert r.status_code == 422
    bad = client.post("/api/session/decisions", json={"key": d["key"], "verdict": "maybe"})
    assert bad.status_code == 422

    # a new session starts with an empty log
    start(client, "mini-cooling")
    assert client.get("/api/session/decisions", params={"t": 3100}).json() == []
    client.delete("/api/session")
    assert client.get("/api/session/decision").status_code == 404


def test_engineer_status_never_returns_key_and_missing_key_is_clear(client):
    from app.api import main as api_main

    settings = api_main.get_settings()
    settings.openai_api_key = None
    status = client.get("/api/agent/status").json()
    assert status == {"enabled": False, "model": settings.openai_model}
    assert "api_key" not in status and "key" not in status
    start(client)
    r = client.post("/api/session/engineer", json={"message": "What is happening?", "t": 100})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]
    assert client.post("/api/session/engineer", json={"message": ""}).status_code == 422


def test_engineer_endpoint_passes_message_snapshot_and_short_history(client, monkeypatch):
    from app.api import main as api_main

    settings = api_main.get_settings()
    settings.openai_api_key = "test-key"
    start(client)
    seen = {}

    def fake_answer(cfg, session, t, message, history):
        seen.update(t=t, message=message, history=history, has_session=session is not None)
        return {
            "answer": "Car #6 is running.",
            "feedback_id": "feedback-1",
            "sources": [],
            "tools_used": [],
            "as_of_seconds": t,
            "model": cfg.openai_model,
        }

    monkeypatch.setattr(api_main, "answer_question", fake_answer)
    r = client.post(
        "/api/session/engineer",
        json={
            "message": "How is the car?",
            "t": 120,
            "history": [{"role": "user", "content": "Hi"}],
        },
    )
    assert r.status_code == 200 and r.json()["answer"] == "Car #6 is running."
    assert seen == {
        "t": 120,
        "message": "How is the car?",
        "history": [{"role": "user", "content": "Hi"}],
        "has_session": True,
    }
    assert client.get("/api/session/engineer/feedback").json() == {
        "total": 0,
        "helpful": 0,
        "unhelpful": 0,
        "helpfulness_rate": None,
    }
    rated = client.post(
        "/api/session/engineer/feedback",
        json={"feedback_id": "feedback-1", "rating": "helpful"},
    )
    assert rated.status_code == 200 and rated.json() == {"recorded": True, "rating": "helpful"}
    assert client.get("/api/session/engineer/feedback").json()["helpful"] == 1
    assert (
        client.post(
            "/api/session/engineer/feedback",
            json={"feedback_id": "feedback-1", "rating": "helpful"},
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/session/engineer",
            json={"message": "x", "history": [{"role": "system", "content": "ignored"}]},
        ).status_code
        == 422
    )

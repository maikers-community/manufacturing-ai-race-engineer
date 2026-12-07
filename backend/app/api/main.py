"""FastAPI application: REST endpoints + WebSocket live stream.

Run (from backend/):  uv run uvicorn app.api.main:app --reload --port 8000
Docs:                 http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent.engineer import EngineerError, answer_question
from app.agent.engineer import status as agent_status
from app.agent.feedback import AgentFeedbackStore
from app.config import get_settings
from app.data.catalog import DATASETS
from app.decision.costs import FAULT_COSTS, assumptions_text
from app.decision.log import StaleDecision
from app.pm.model import get_model
from app.sim.channels import CHANNELS_BY_NAME, channel_catalog
from app.sim.engine import DatasetNotAvailable, RaceSimulator
from app.sim.faults import FAULT_TYPES
from app.sim.scenario import load_scenarios
from app.strategy.priors import get_priors

from .session import SessionManager, SimulationSession, compact_race_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.scenarios = load_scenarios(settings.scenarios_dir)
    app.state.sessions = SessionManager()
    app.state.agent_feedback = AgentFeedbackStore(settings.data_dir / "agent-feedback.jsonl")
    yield


app = FastAPI(title="Paddock Pulse API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ models
class StartSessionRequest(BaseModel):
    scenario_id: str
    speed: float = Field(default=10.0, gt=0, le=3600)
    start_at_s: float | None = Field(default=None, ge=0)
    autoplay: bool = True


class VerdictRequest(BaseModel):
    key: str = Field(min_length=1, max_length=200)
    verdict: Literal["approved", "rejected"]
    note: str | None = Field(default=None, max_length=500)
    t: float | None = Field(default=None, ge=0)


class AgentTurn(BaseModel):
    role: Literal["user", "model"]
    content: str = Field(min_length=1, max_length=2000)


class EngineerQuestionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    t: float | None = Field(default=None, ge=0)
    history: list[AgentTurn] = Field(default_factory=list, max_length=10)


class EngineerFeedbackRequest(BaseModel):
    feedback_id: str = Field(min_length=1, max_length=64)
    rating: Literal["helpful", "unhelpful"]
    comment: str | None = Field(default=None, max_length=500)


class ControlRequest(BaseModel):
    action: Literal["play", "pause", "seek", "speed"]
    value: float | None = None


# ----------------------------------------------------------------- helpers
def _session() -> SimulationSession:
    s = app.state.sessions.current
    if s is None:
        raise HTTPException(404, "No active session. POST /api/session first.")
    return s


def _t(session: SimulationSession, t: float | None) -> float:
    if t is None:
        return session.clock.now()
    if t < 0 or t > session.sim.duration:
        raise HTTPException(422, f"t must be within [0, {session.sim.duration:.0f}]")
    return t


# -------------------------------------------------------------- endpoints
@app.get("/api/health")
def health() -> dict:
    settings = app.state.settings
    return {
        "status": "ok",
        "datasets_ready": {d.id: d.is_downloaded(settings.raw_dir) for d in DATASETS.values()},
        "session_active": app.state.sessions.current is not None,
    }


@app.get("/api/datasets")
def datasets() -> list[dict]:
    raw = app.state.settings.raw_dir
    return [
        {
            "id": d.id,
            "name": d.name,
            "description": d.description,
            "year": d.year,
            "series": d.series,
            "downloaded": d.is_downloaded(raw),
            "source_urls": [d.url(f) for f in d.files],
        }
        for d in DATASETS.values()
    ]


@app.get("/api/scenarios")
def scenarios() -> list[dict]:
    return [s.model_dump() for s in app.state.scenarios.values()]


@app.get("/api/channels")
def channels() -> list[dict]:
    return channel_catalog()


@app.get("/api/fault-types")
def fault_types() -> list[dict]:
    return [
        {
            "id": f.id,
            "component": f.component,
            "description": f.description,
            "channels": list(f.effects),
            "causes_failure": f.causes_failure,
            "failure_mode": f.failure_mode,
        }
        for f in FAULT_TYPES.values()
    ]


@app.post("/api/session")
def start_session(req: StartSessionRequest) -> dict:
    scenario = app.state.scenarios.get(req.scenario_id)
    if scenario is None:
        raise HTTPException(404, f"Unknown scenario '{req.scenario_id}'")
    try:
        sim = RaceSimulator(scenario, raw_dir=app.state.settings.raw_dir)
    except DatasetNotAvailable as exc:
        raise HTTPException(409, str(exc)) from exc
    if req.start_at_s is not None and req.start_at_s > sim.duration:
        raise HTTPException(422, "start_at_s is after the end of the race")
    session = app.state.sessions.start(sim, req.speed, req.start_at_s, req.autoplay)
    return {**session.status(), "info": sim.info()}


@app.get("/api/session")
def session_status() -> dict:
    s = _session()
    return {**s.status(), "info": s.sim.info()}


@app.delete("/api/session")
def stop_session() -> dict:
    app.state.sessions.stop()
    return {"stopped": True}


@app.post("/api/session/control")
def control(req: ControlRequest) -> dict:
    s = _session()
    if req.action == "seek" and req.value is not None and not (0 <= req.value <= s.sim.duration):
        raise HTTPException(422, "seek value outside race duration")
    try:
        return s.control(req.action, req.value)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/session/frame")
def frame(t: float | None = None) -> dict:
    s = _session()
    return s.sim.frame_at(_t(s, t))


@app.get("/api/session/race")
def race(t: float | None = None, cls: str | None = Query(default=None, alias="class")) -> dict:
    s = _session()
    return compact_race_state(s.sim.race_state(_t(s, t), cls=cls))


@app.get("/api/session/events")
def events(
    t0: float = 0.0, t1: float | None = None, scope: Literal["focus", "all"] = "focus"
) -> list[dict]:
    s = _session()
    return s.sim.events_between(t0, _t(s, t1), scope=scope)


@app.get("/api/session/telemetry")
def telemetry(
    t0: float, t1: float, dt: float = Query(default=1.0, gt=0), channels: str | None = None
) -> dict:
    """Historical samples for charts. Max 5000 points per request."""
    s = _session()
    if t1 <= t0:
        raise HTTPException(422, "t1 must be greater than t0")
    if (t1 - t0) / dt > 5000:
        raise HTTPException(422, "Too many points (max 5000); increase dt")
    df = s.sim.car.frames_range(_t(s, t0), _t(s, t1), dt)
    cols = ["t", "lap", "status"] + (
        [c for c in channels.split(",") if c in df.columns]
        if channels
        else [c for c in df.columns if c not in ("t", "lap", "status", "in_pit")]
    )
    return {"columns": cols, "rows": df[cols].values.tolist()}


@app.get("/api/session/track")
def track() -> dict:
    """Circuit layout (real OSM geometry), named corners, sectors, pit lane."""
    return _session().sim.track_info()


@app.get("/api/session/laps")
def laps(t: float | None = None) -> list[dict]:
    """Focus car: completed laps with sectors, stint/tyre info and per-lap sensor summary."""
    s = _session()
    return s.sim.laps(_t(s, t))


@app.get("/api/session/laptimes")
def laptimes(t: float | None = None, cls: str | None = Query(default=None, alias="class")) -> dict:
    """Lap times of all cars (or one class) completed by time t."""
    s = _session()
    return s.sim.lap_times(_t(s, t), cls)


@app.get("/api/session/weather")
def weather_hist(t: float | None = None, step_s: float = Query(default=300.0, ge=10)) -> dict:
    """Real trackside weather history up to time t."""
    s = _session()
    return s.sim.weather_history(_t(s, t), step_s)


@app.get("/api/pm/model")
def pm_model() -> dict:
    """What the predictive-maintenance model is and what it learned (for transparency)."""
    try:
        m = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    sigs = []
    for k, sig in m.signatures.items():
        ft = FAULT_TYPES.get(k)
        order = sorted(range(len(m.signals)), key=lambda i: -abs(sig.vector[i]))[:4]
        sigs.append(
            {
                "fault": k,
                "component": ft.component if ft else k,
                "causes_failure": sig.causes_failure,
                "failure_mode": ft.failure_mode if ft else "",
                "growth_exponent": sig.shape,
                "main_channels": [
                    {"channel": m.signals[i], "z_at_failure": round(float(sig.vector[i]), 1)}
                    for i in order
                ],
            }
        )
    return {
        "trained_on": m.meta.get("trained_on"),
        "meta": m.meta,
        "signals": [
            {"name": c, "label": CHANNELS_BY_NAME[c].label if c in CHANNELS_BY_NAME else c}
            for c in m.signals
        ],
        "context": m.context,
        "watch_threshold": m.watch_threshold,
        "alert_threshold": m.alert_threshold,
        "ewma_lambda": m.ewma_lambda,
        "signatures": sigs,
    }


@app.get("/api/session/health")
def session_health(t: float | None = None, history: bool = True) -> dict:
    """Predictive maintenance for the focus car: anomaly score, diagnosis, time to failure.

    Uses only laps completed by time t (no hidden truth, no future data).
    """
    s = _session()
    try:
        return s.sim.health(_t(s, t), history=history)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/strategy/priors")
def strategy_priors() -> dict:
    """What the strategy engine learned from the historical race (for transparency)."""
    try:
        p = get_priors()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    gl = p["green_lap_s"]

    def loss(v: list[float]) -> dict:
        x = np.asarray(v, float) * gl
        return {
            "n": len(x),
            "median_s": round(float(np.median(x)), 1),
            "mean_s": round(float(np.mean(x)), 1),
        }

    return {
        "trained_on": p["trained_on"],
        "class": p["class"],
        "green_lap_s": gl,
        "fuel_effect_s_per_lap": p["fuel_effect_s_per_lap"],
        "tyre_age_s_per_lap": p["tyre_age_s_per_lap"],
        "lap_noise_sd_s": p["lap_noise_sd_s"],
        "speed_factor": p["speed_factor"],
        "pit_loss": {k: loss(v) for k, v in p["pit"]["loss_laps"].items()},
        "pit": {k: v for k, v in p["pit"].items() if k != "loss_laps"},
        "stint_laps_median": float(np.median(p["stint_laps"])),
        "neutralisations": {
            "green_hours": p["neutral"]["green_hours"],
            **{
                k: {
                    "count": p["neutral"][k]["count"],
                    "median_duration_s": float(np.median(p["neutral"][k]["durations_s"])),
                }
                for k in ("SC", "FCY")
            },
        },
        "opportunistic_pit": p["opportunistic_pit"],
        "assumptions": p["assumptions"],
    }


@app.get("/api/session/strategy")
def session_strategy(t: float | None = None) -> dict:
    """Strategy for the focus car: outlook (SC/FCY, rain), rival pit predictions and pit
    options ranked by Monte Carlo simulation. Uses only information available at time t."""
    s = _session()
    try:
        return s.sim.strategy(_t(s, t))
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/decision/costs")
def decision_costs() -> dict:
    """Repair times and failure costs used by the combined decision (for transparency)."""
    return {
        "faults": [
            {
                "fault": c.fault,
                "repair": c.repair,
                "repair_s": c.repair_s,
                "failure": c.failure,
                "failure_cost_s": c.cost_of_failure_s(),
            }
            for c in FAULT_COSTS.values()
        ],
        "assumptions": assumptions_text(),
    }


def _decision(s: SimulationSession, t: float) -> dict:
    try:
        d = s.sim.decision(t)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    d["approval"] = s.decisions.latest_for(d["key"], until_t=t)
    return d


@app.get("/api/session/decision")
def session_decision(t: float | None = None) -> dict:
    """The combined call at t: car health and strategy in one cost model. A proposal - a human
    approves or rejects it (POST /api/session/decisions). Uses only information known at t."""
    s = _session()
    return _decision(s, _t(s, t))


@app.get("/api/agent/status")
def engineer_status() -> dict:
    """Whether the OpenAI race engineer is configured; never returns the API key."""
    return agent_status(get_settings())


@app.post("/api/session/engineer")
def ask_engineer(req: EngineerQuestionRequest) -> dict:
    """Ask OpenAI about the active race using read-only live and historical tools."""
    s = _session()
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(503, "OpenAI is not configured. Set OPENAI_API_KEY in backend/.env.")
    try:
        result = answer_question(
            settings,
            s,
            _t(s, req.t),
            req.message,
            [turn.model_dump() for turn in req.history],
        )
        app.state.agent_feedback.register(
            result["feedback_id"],
            {
                "t": result["as_of_seconds"],
                "scenario_id": s.sim.scenario.id,
                "model": result["model"],
                "tools_used": result["tools_used"],
                "question": req.message,
                "answer": result["answer"],
            },
        )
        return result
    except EngineerError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/session/engineer/feedback")
def engineer_feedback_summary() -> dict:
    """Aggregate ratings collected locally for this backend installation."""
    _session()
    return app.state.agent_feedback.summary()


@app.post("/api/session/engineer/feedback")
def record_engineer_feedback(req: EngineerFeedbackRequest) -> dict:
    """Record one human rating for a recently returned engineer answer."""
    _session()
    try:
        entry = app.state.agent_feedback.record(req.feedback_id, req.rating, req.comment)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"recorded": True, "rating": entry["rating"]}


@app.get("/api/session/decisions")
def decision_log(t: float | None = None) -> list[dict]:
    """Approvals and rejections so far (up to race time t)."""
    s = _session()
    return s.decisions.entries(until_t=_t(s, t))


@app.post("/api/session/decisions")
def decide_verdict(req: VerdictRequest) -> dict:
    """Approve or reject the current call. `key` must match the call the human was shown;
    if the call has changed since, 409 is returned with the new one."""
    s = _session()
    t = _t(s, req.t)
    d = _decision(s, t)
    try:
        entry = s.decisions.record(d, req.key, req.verdict, req.note)
    except StaleDecision as exc:
        raise HTTPException(409, {"message": str(exc), "decision": d}) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return entry


@app.get("/api/session/truth")
def truth(t: float | None = None) -> dict:
    """Hidden fault ground truth - for debugging and model evaluation, not for the UI."""
    s = _session()
    tt = _t(s, t)
    return {"t": tt, "faults": s.sim.truth_at(tt)}


# -------------------------------------------------------------- websocket
@app.websocket("/ws/stream")
async def stream(
    ws: WebSocket,
    hz: float = 10.0,
    scope: str = "focus",
    standings_every_s: float = 1.0,
    truth: bool = False,
):
    """Push live ticks: telemetry frame + new events (+ standings every `standings_every_s`)."""
    await ws.accept()
    hz = min(max(hz, 0.5), 30.0)
    session_id = None
    last_t = None
    last_standings = 0.0
    loop = asyncio.get_running_loop()
    try:
        while True:
            s = app.state.sessions.current
            if s is None:
                await ws.send_json({"type": "idle"})
                session_id = None
                await asyncio.sleep(1.0)
                continue
            if s.id != session_id:
                session_id, last_t, last_standings = s.id, None, 0.0
                await ws.send_json({"type": "session", **s.status(), "info": s.sim.info()})
            t = s.clock.now()
            if last_t is None or t < last_t:
                evs = []  # first tick or rewound - don't replay history
            else:
                evs = s.sim.events_between(last_t, t, scope=scope)
            msg = {"type": "tick", **s.status(), "frame": s.sim.frame_at(t), "events": evs}
            now = loop.time()
            if (
                now - last_standings >= standings_every_s
                or last_t is None
                or (last_t is not None and t < last_t)
            ):
                msg["race"] = compact_race_state(s.sim.race_state(t))
                last_standings = now
            if truth:
                msg["truth"] = s.sim.truth_at(t)
            last_t = t
            await ws.send_json(msg)
            await asyncio.sleep(1.0 / hz)
    except WebSocketDisconnect:
        return

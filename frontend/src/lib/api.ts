import type {
  CombinedDecision,
  DecisionLogEntry,
  AgentReadiness,
  EngineerReply,
  EngineerFeedbackSummary,
  ChannelSpec,
  HealthAssessment,
  LapSummary,
  LapTimes,
  Scenario,
  SessionInfo,
  SessionStatus,
  StrategyAssessment,
  TrackInfo,
  WeatherHistory,
} from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/$/,
  "",
);

export function wsUrl(path: string, params: Record<string, string | number | boolean> = {}) {
  const base = API_URL.replace(/^http/, "ws");
  const qs = new URLSearchParams(
    Object.entries(params).map(([k, v]) => [k, String(v)]),
  ).toString();
  return `${base}${path}${qs ? `?${qs}` : ""}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not json */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    request<{ status: string; datasets_ready: Record<string, boolean>; session_active: boolean }>(
      "/api/health",
    ),
  scenarios: () => request<Scenario[]>("/api/scenarios"),
  channels: () => request<ChannelSpec[]>("/api/channels"),
  startSession: (body: { scenario_id: string; speed: number; autoplay?: boolean }) =>
    request<SessionStatus & { info: SessionInfo }>("/api/session", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  stopSession: () => request<{ stopped: boolean }>("/api/session", { method: "DELETE" }),
  track: () => request<TrackInfo>("/api/session/track"),
  laps: (t: number) => request<LapSummary[]>(`/api/session/laps?t=${t}`),
  lapTimes: (t: number, cls?: string) =>
    request<LapTimes>(`/api/session/laptimes?t=${t}${cls ? `&class=${encodeURIComponent(cls)}` : ""}`),
  weather: (t: number, stepS = 300) =>
    request<WeatherHistory>(`/api/session/weather?t=${t}&step_s=${stepS}`),
  telemetry: (t0: number, t1: number, dt: number, channels: string[]) =>
    request<{ columns: string[]; rows: (number | string)[][] }>(
      `/api/session/telemetry?t0=${Math.max(0, t0)}&t1=${t1}&dt=${dt}&channels=${channels.join(",")}`,
    ),
  sessionHealth: (t: number, history = true) =>
    request<HealthAssessment>(`/api/session/health?t=${t}&history=${history}`),
  sessionStrategy: (t: number) => request<StrategyAssessment>(`/api/session/strategy?t=${t}`),
  sessionDecision: (t: number) => request<CombinedDecision>(`/api/session/decision?t=${t}`),
  decisionLog: (t: number) => request<DecisionLogEntry[]>(`/api/session/decisions?t=${t}`),
  decideVerdict: (body: { key: string; verdict: "approved" | "rejected"; note?: string; t: number }) =>
    request<DecisionLogEntry>("/api/session/decisions", { method: "POST", body: JSON.stringify(body) }),
  agentStatus: () => request<AgentReadiness>("/api/agent/status"),
  askEngineer: (body: { message: string; t: number; history: { role: "user" | "model"; content: string }[] }) =>
    request<EngineerReply>("/api/session/engineer", { method: "POST", body: JSON.stringify(body) }),
  rateEngineerAnswer: (body: { feedback_id: string; rating: "helpful" | "unhelpful" }) =>
    request<{ recorded: boolean; rating: "helpful" | "unhelpful" }>("/api/session/engineer/feedback", { method: "POST", body: JSON.stringify(body) }),
  engineerFeedbackSummary: () => request<EngineerFeedbackSummary>("/api/session/engineer/feedback"),
  control: (action: "play" | "pause" | "seek" | "speed", value?: number) =>
    request<SessionStatus>("/api/session/control", {
      method: "POST",
      body: JSON.stringify({ action, value }),
    }),
};

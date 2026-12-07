import { describe, expect, it } from "vitest";
import { initialStreamState, MAX_EVENTS, streamReducer, type StreamState } from "./stream";
import type { Frame, RaceEvent, SessionInfo, StreamMessage } from "./types";

const status = { session_id: 1, scenario_id: "s", playing: true, speed: 60, duration_s: 86400, finished: false };
const info = { focus_car: { car: "6" } } as unknown as SessionInfo;
const frame = { t: 0, channels: {} } as unknown as Frame;
const ev = (t: number): RaceEvent => ({ t, type: "lap", car: "6", message: `e${t}`, data: {} });

const tick = (t: number, events: RaceEvent[] = [], race = false): StreamMessage => ({
  type: "tick",
  ...status,
  t,
  frame: { ...frame, t },
  events,
  ...(race ? { race: { t, flag: "GF", flag_name: "GREEN", weather: {} as never, focus: null, standings: [] } } : {}),
});

function apply(state: StreamState, ...msgs: StreamMessage[]) {
  return msgs.reduce((s, msg) => streamReducer(s, { kind: "message", msg }), state);
}

describe("streamReducer", () => {
  it("tracks connection", () => {
    const s = streamReducer(initialStreamState, { kind: "connected" });
    expect(s.connected).toBe(true);
    expect(streamReducer(s, { kind: "disconnected" }).connected).toBe(false);
  });

  it("resets on new session and keeps connection flag", () => {
    let s = streamReducer(initialStreamState, { kind: "connected" });
    s = apply(s, { type: "session", ...status, t: 10, info }, tick(20, [ev(15)]));
    expect(s.events).toHaveLength(1);
    s = apply(s, { type: "session", ...status, session_id: 2, t: 0, info });
    expect(s.events).toHaveLength(0);
    expect(s.frame).toBeNull();
    expect(s.connected).toBe(true);
    expect(s.status?.session_id).toBe(2);
  });

  it("prepends events newest-first and caps the log", () => {
    let s = apply(initialStreamState, { type: "session", ...status, t: 0, info }, tick(10, [ev(1), ev(2)]));
    expect(s.events.map((e) => e.t)).toEqual([2, 1]);
    s = apply(s, tick(20, [ev(15)]));
    expect(s.events.map((e) => e.t)).toEqual([15, 2, 1]);
    const many = Array.from({ length: MAX_EVENTS + 50 }, (_, i) => ev(100 + i));
    s = apply(s, tick(1000, many));
    expect(s.events).toHaveLength(MAX_EVENTS);
    expect(s.events[0].t).toBe(100 + MAX_EVENTS + 49);
  });

  it("keeps last race state when a tick has none, and clears log on rewind", () => {
    let s = apply(initialStreamState, { type: "session", ...status, t: 0, info }, tick(100, [ev(50)], true));
    expect(s.race?.t).toBe(100);
    s = apply(s, tick(110));
    expect(s.race?.t).toBe(100);
    expect(s.frame?.t).toBe(110);
    s = apply(s, tick(5)); // seek backwards
    expect(s.events).toHaveLength(0);
  });

  it("goes idle when the session stops", () => {
    let s = apply(initialStreamState, { type: "session", ...status, t: 0, info }, tick(10));
    s = apply(s, { type: "idle" });
    expect(s.idle).toBe(true);
    expect(s.status).toBeNull();
  });
});

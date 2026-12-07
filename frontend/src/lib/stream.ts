import type {
  FaultTruth,
  Frame,
  RaceEvent,
  RaceState,
  SessionInfo,
  SessionStatus,
  StreamMessage,
} from "./types";

export const MAX_EVENTS = 300;

export interface StreamState {
  connected: boolean;
  idle: boolean;
  status: SessionStatus | null;
  info: SessionInfo | null;
  frame: Frame | null;
  race: RaceState | null;
  truth: FaultTruth[] | null;
  events: RaceEvent[]; // newest first
}

export const initialStreamState: StreamState = {
  connected: false,
  idle: true,
  status: null,
  info: null,
  frame: null,
  race: null,
  truth: null,
  events: [],
};

export type StreamAction =
  | { kind: "connected" }
  | { kind: "disconnected" }
  | { kind: "message"; msg: StreamMessage };

function pickStatus(m: SessionStatus): SessionStatus {
  return {
    session_id: m.session_id,
    scenario_id: m.scenario_id,
    t: m.t,
    playing: m.playing,
    speed: m.speed,
    duration_s: m.duration_s,
    finished: m.finished,
  };
}

/** Pure reducer for the live stream - unit tested. */
export function streamReducer(state: StreamState, action: StreamAction): StreamState {
  switch (action.kind) {
    case "connected":
      return { ...state, connected: true };
    case "disconnected":
      return { ...state, connected: false };
    case "message": {
      const m = action.msg;
      if (m.type === "idle") {
        return { ...initialStreamState, connected: state.connected, idle: true };
      }
      if (m.type === "session") {
        // new session: reset everything that belonged to the previous one
        return {
          ...initialStreamState,
          connected: state.connected,
          idle: false,
          status: pickStatus(m),
          info: m.info,
        };
      }
      // tick
      const rewound = state.status != null && m.t < state.status.t;
      const newEvents = [...m.events].reverse();
      const events = rewound
        ? newEvents
        : [...newEvents, ...state.events].slice(0, MAX_EVENTS);
      return {
        ...state,
        idle: false,
        status: pickStatus(m),
        frame: m.frame,
        race: m.race ?? state.race,
        truth: m.truth ?? state.truth,
        events,
      };
    }
  }
}

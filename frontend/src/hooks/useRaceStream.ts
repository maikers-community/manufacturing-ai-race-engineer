"use client";

import { useEffect, useReducer, useRef } from "react";
import { wsUrl } from "@/lib/api";
import { initialStreamState, streamReducer } from "@/lib/stream";
import type { StreamMessage } from "@/lib/types";

/**
 * Subscribes to the backend's /ws/stream and reconnects automatically.
 * `onMessage` (optional) is called for every message, e.g. to feed chart buffers.
 */
export function useRaceStream(
  opts: { hz?: number; truth?: boolean; onMessage?: (msg: StreamMessage) => void } = {},
) {
  const { hz = 10, truth = false, onMessage } = opts;
  const [state, dispatch] = useReducer(streamReducer, initialStreamState);
  const handler = useRef(onMessage);

  useEffect(() => {
    handler.current = onMessage;
  }, [onMessage]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | null = null;
    let closed = false;

    const connect = () => {
      ws = new WebSocket(wsUrl("/ws/stream", { hz, truth }));
      ws.onopen = () => dispatch({ kind: "connected" });
      ws.onmessage = (ev) => {
        let msg: StreamMessage;
        try {
          msg = JSON.parse(ev.data) as StreamMessage;
        } catch {
          return; // ignore malformed
        }
        dispatch({ kind: "message", msg });
        handler.current?.(msg);
      };
      ws.onclose = () => {
        dispatch({ kind: "disconnected" });
        if (!closed) retry = setTimeout(connect, 1500);
      };
      ws.onerror = () => ws?.close();
    };
    connect();
    return () => {
      closed = true;
      if (retry) clearTimeout(retry);
      ws?.close();
    };
  }, [hz, truth]);

  return state;
}

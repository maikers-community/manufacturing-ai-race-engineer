"use client";

import { useCallback, useRef, useState } from "react";
import { api } from "@/lib/api";
import { SeriesBuffer, isJump, telemetryRows } from "@/lib/series";
import type { StreamMessage } from "@/lib/types";

export const TRACE_CHANNELS = ["speed_kph", "throttle_pct", "brake_pct", "rpm"];
export const TREND_CHANNELS = [
  "coolant_temp_c",
  "engine_oil_temp_c",
  "gearbox_oil_temp_c",
  "ers_battery_temp_c",
  "coolant_pressure_bar",
  "engine_oil_pressure_bar",
  "coolant_pump_vibration_g",
  "gearbox_vibration_g",
  "vibration_chassis_g",
  "brake_temp_fl_c",
  "brake_temp_fr_c",
  "tyre_pressure_fl_bar",
  "tyre_pressure_fr_bar",
  "tyre_pressure_rl_bar",
  "tyre_pressure_rr_bar",
  "virtual_energy_pct",
];

export const TRACE_WINDOW_S = 120;
export const TREND_WINDOW_S = 45 * 60;
const TREND_SPACING_S = 5;

/**
 * Rolling telemetry buffers fed directly by stream messages (call `ingest` from the
 * WebSocket handler).
 * - trace: last 2 minutes at stream resolution (speed / throttle / brake)
 * - trend: last 45 minutes, one sample per 5 s of race time (temperatures, pressures, ...)
 * After a seek or a new session the buffers are backfilled from /api/session/telemetry.
 */
export function useTelemetryHistory() {
  const [trace] = useState(() => new SeriesBuffer(TRACE_CHANNELS, TRACE_WINDOW_S));
  const [trend] = useState(() => new SeriesBuffer(TREND_CHANNELS, TREND_WINDOW_S, TREND_SPACING_S));
  const [version, setVersion] = useState(0);
  const prevT = useRef<number | null>(null);
  const sessionId = useRef<number | null>(null);
  const loadSeq = useRef(0);

  const ingest = useCallback(
    (msg: StreamMessage) => {
      if (msg.type !== "tick") return;
      const t = msg.frame.t;
      const newSession = msg.session_id !== sessionId.current;
      if (newSession || isJump(prevT.current, t, msg.speed)) {
        sessionId.current = msg.session_id;
        prevT.current = t;
        const seq = ++loadSeq.current;
        trace.reset();
        trend.reset();
        setVersion((v) => v + 1);
        Promise.all([
          api.telemetry(t - TRACE_WINDOW_S, t, 0.5, TRACE_CHANNELS),
          api.telemetry(t - TREND_WINDOW_S, t, 10, TREND_CHANNELS),
        ])
          .then(([tr, td]) => {
            if (seq !== loadSeq.current) return; // superseded by a newer jump
            trace.load(telemetryRows(tr));
            trend.load(telemetryRows(td));
            setVersion((v) => v + 1);
          })
          .catch(() => {
            /* history is best-effort; live data keeps flowing */
          });
        return;
      }
      prevT.current = t;
      trace.push(t, msg.frame.channels);
      trend.push(t, msg.frame.channels);
      setVersion((v) => v + 1);
    },
    [trace, trend],
  );

  return { trace, trend, version, ingest };
}

"use client";

import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type {
  HealthAssessment,
  LapSummary,
  LapTimes,
  SessionInfo,
  SessionStatus,
  StrategyAssessment,
  TrackInfo,
  WeatherHistory,
} from "@/lib/types";

const REFRESH_MS = 2500;

interface Snapshot {
  sessionId: number;
  laps: LapSummary[];
  lapTimes: LapTimes;
  weather: WeatherHistory;
  health: HealthAssessment | null;
}

/**
 * Slower-moving dashboard data: track layout (once per session), plus focus-car lap
 * summaries, class lap times and weather history (refreshed while the replay runs).
 * Data is keyed by session id, so nothing from a previous session is ever shown.
 */
export function useDashboardData(status: SessionStatus | null, info: SessionInfo | null) {
  const [track, setTrack] = useState<{ sessionId: number; data: TrackInfo } | null>(null);
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [strategy, setStrategy] = useState<{ sessionId: number; data: StrategyAssessment } | null>(null);
  const strategyInFlight = useRef(false);
  const strategyLastT = useRef<number | null>(null);
  const statusRef = useRef(status);
  const inFlight = useRef(false);
  const lastT = useRef<number | null>(null);
  const sessionId = status?.session_id ?? null;
  const cls = info?.focus_car.class;

  useEffect(() => {
    statusRef.current = status;
  }, [status]);

  // track: once per session
  useEffect(() => {
    if (sessionId == null) return;
    let alive = true;
    api
      .track()
      .then((data) => alive && setTrack({ sessionId, data }))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [sessionId]);

  // periodic refresh of history views
  useEffect(() => {
    if (sessionId == null) return;
    let alive = true;
    lastT.current = null;
    const refresh = async () => {
      const s = statusRef.current;
      if (!s || s.session_id !== sessionId || inFlight.current) return;
      if (lastT.current != null && Math.abs(s.t - lastT.current) < 1) return; // nothing new
      inFlight.current = true;
      const t = s.t;
      try {
        const [laps, lapTimes, weather, health] = await Promise.all([
          api.laps(t),
          api.lapTimes(t, cls),
          api.weather(t),
          // the health model may be missing (not trained): the rest of the dashboard still works
          api.sessionHealth(t).catch(() => null),
        ]);
        if (!alive) return;
        lastT.current = t;
        setSnap({ sessionId, laps, lapTimes, weather, health });
      } catch {
        /* keep previous data */
      } finally {
        inFlight.current = false;
      }
    };
    const first = setTimeout(refresh, 0);
    const id = setInterval(refresh, REFRESH_MS);
    return () => {
      alive = false;
      clearTimeout(first);
      clearInterval(id);
    };
  }, [sessionId, cls]);

  // strategy: its own loop - the Monte Carlo takes ~0.5 s and must not delay the rest
  useEffect(() => {
    if (sessionId == null) return;
    let alive = true;
    strategyLastT.current = null;
    const refresh = async () => {
      const s = statusRef.current;
      if (!s || s.session_id !== sessionId || strategyInFlight.current) return;
      if (strategyLastT.current != null && Math.abs(s.t - strategyLastT.current) < 1) return;
      strategyInFlight.current = true;
      try {
        const data = await api.sessionStrategy(s.t);
        if (!alive) return;
        strategyLastT.current = s.t;
        setStrategy({ sessionId, data });
      } catch {
        /* strategy priors missing or backend busy: keep previous */
      } finally {
        strategyInFlight.current = false;
      }
    };
    const first = setTimeout(refresh, 0);
    const id = setInterval(refresh, REFRESH_MS);
    return () => {
      alive = false;
      clearTimeout(first);
      clearInterval(id);
    };
  }, [sessionId]);

  const current = snap && snap.sessionId === sessionId ? snap : null;
  return {
    track: track && track.sessionId === sessionId ? track.data : null,
    laps: current?.laps ?? [],
    lapTimes: current?.lapTimes ?? null,
    weather: current?.weather ?? null,
    health: current?.health ?? null,
    strategy: strategy && strategy.sessionId === sessionId ? strategy.data : null,
  };
}

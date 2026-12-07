"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { CombinedDecision, SessionStatus } from "@/lib/types";

const REFRESH_MS = 2500;

export function useCombinedDecision(status: SessionStatus | null) {
  const [snapshot, setSnapshot] = useState<{ sessionId: number; decision: CombinedDecision } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);
  const statusRef = useRef(status);
  const lastT = useRef<number | null>(null);
  const sessionId = status?.session_id ?? null;
  useEffect(() => { statusRef.current = status; }, [status]);

  const refresh = useCallback(async (id: number, t: number) => {
    const decision = await api.sessionDecision(t);
    setSnapshot({ sessionId: id, decision });
    lastT.current = t;
  }, []);

  useEffect(() => {
    if (sessionId == null) return;
    let alive = true;
    lastT.current = null;
    const tick = async () => {
      const current = statusRef.current;
      if (!current || current.session_id !== sessionId || inFlight.current) return;
      if (lastT.current != null && Math.abs(current.t - lastT.current) < 1) return;
      inFlight.current = true;
      try {
        const d = await api.sessionDecision(current.t);
        if (alive) { setSnapshot({ sessionId, decision: d }); lastT.current = current.t; }
      } catch { /* retain the last usable proposal while the backend is busy */ }
      finally { inFlight.current = false; }
    };
    const first = setTimeout(tick, 0);
    const interval = setInterval(tick, REFRESH_MS);
    return () => { alive = false; clearTimeout(first); clearInterval(interval); };
  }, [sessionId]);

  const submitVerdict = useCallback(async (verdict: "approved" | "rejected") => {
    if (!snapshot) return;
    setBusy(true); setError(null);
    try {
      await api.decideVerdict({ key: snapshot.decision.key, verdict, t: snapshot.decision.t });
      await refresh(snapshot.sessionId, snapshot.decision.t);
    } catch (e) {
      const err = e as Error;
      setError(err.message);
      // A stale proposal includes a changed decision; refresh it so the user can review it.
      const current = statusRef.current;
      if (current?.session_id === snapshot.sessionId) await refresh(snapshot.sessionId, current.t).catch(() => {});
    } finally { setBusy(false); }
  }, [refresh, snapshot]);

  return { decision: snapshot?.sessionId === sessionId ? snapshot.decision : null, busy, error, submitVerdict };
}

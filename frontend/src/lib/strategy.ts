import { formatRaceTime } from "./format";
import type { RivalPrediction, StrategyAction, StrategyAssessment, StrategyOption } from "./types";

/** Recommendation chip: text + icon, so the call never depends on colour alone. */
export const ACTION_STYLE: Record<StrategyAction, { label: string; icon: string; className: string }> = {
  BOX_NOW: { label: "BOX THIS LAP", icon: "▼", className: "bg-sky-600 text-white" },
  BOX_EARLY: { label: "BOX EARLY", icon: "▽", className: "bg-sky-800 text-white" },
  STAY_OUT: { label: "STAY OUT", icon: "▶", className: "bg-zinc-700 text-white" },
  NONE: { label: "NO DECISION", icon: "–", className: "bg-zinc-800 text-zinc-300" },
};

/** +12.4 -> "+12s", -5 -> "−5s" (true minus sign for readability) */
export function formatDelta(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s)) return "-";
  const r = Math.round(s);
  if (r === 0) return "±0s";
  return r > 0 ? `+${r}s` : `−${Math.abs(r)}s`;
}

export function pct(p: number | null | undefined): string {
  if (p == null || !Number.isFinite(p)) return "-";
  return `${Math.round(p * 100)}%`;
}

/**
 * Horizontal geometry for the outcome-range bars: one shared axis (seconds vs the plan)
 * for all options, so they are directly comparable. Values are % of the bar width.
 */
export function intervalGeometry(options: StrategyOption[]) {
  const lo = Math.min(0, ...options.map((o) => o.delta_s.p10));
  const hi = Math.max(0, ...options.map((o) => o.delta_s.p90));
  const span = Math.max(hi - lo, 1);
  const x = (v: number) => ((v - lo) / span) * 100;
  return {
    min: lo,
    max: hi,
    zero: x(0),
    rows: options.map((o) => ({
      id: o.id,
      left: x(o.delta_s.p10),
      width: Math.max(x(o.delta_s.p90) - x(o.delta_s.p10), 0.5),
      mean: x(o.delta_s.mean),
    })),
  };
}

/** uPlot data for the outlook chart: [race time, P(SC/FCY by then) %, P(rain then) %]. */
export function outlookChartData(s: StrategyAssessment | null): (number | null)[][] {
  if (!s) return [[], [], []];
  return [
    s.outlook.map((o) => o.t),
    s.outlook.map((o) => Math.round(o.p_neutral_by * 1000) / 10),
    s.outlook.map((o) => (o.p_rain == null ? null : Math.round(o.p_rain * 1000) / 10)),
  ];
}

/** "lap 105–109 (~6:42)", "in pit lane", "-" */
export function pitWindowText(r: RivalPrediction): string {
  if (r.status !== "running") return "-";
  if (r.in_pit) return "in pit lane";
  if (r.next_pit_lap == null) return "-";
  const lap =
    r.next_pit_lap_lo != null && r.next_pit_lap_hi != null && r.next_pit_lap_hi > r.next_pit_lap_lo
      ? `lap ${r.next_pit_lap_lo}–${r.next_pit_lap_hi}`
      : `lap ${r.next_pit_lap}`;
  return r.next_pit_t != null ? `${lap} (~${formatRaceTime(r.next_pit_t)})` : lap;
}

/** Class rivals worth watching: the class top 3 and the cars around us, in order. */
export function rivalsToShow(rivals: RivalPrediction[], focus: string, around = 3): RivalPrediction[] {
  const running = rivals.filter((r) => r.status === "running" || r.car === focus);
  const me = running.findIndex((r) => r.car === focus);
  const keep = new Set<string>();
  running.slice(0, 3).forEach((r) => keep.add(r.car));
  if (me >= 0) running.slice(Math.max(0, me - around), me + around + 1).forEach((r) => keep.add(r.car));
  return running.filter((r) => keep.has(r.car));
}

/** Seconds to "+12s ahead" / "8s behind" relative to our car. */
export function gapText(gap: number | null, isFocus: boolean): string {
  if (isFocus) return "us";
  if (gap == null) return "-";
  if (Math.abs(gap) < 0.5) return "level";
  return gap > 0 ? `${Math.round(gap)}s ahead` : `${Math.round(-gap)}s behind`;
}

export function flagKindLabel(kind: string): string {
  return { green: "Green", SC: "Safety car", FCY: "Full course yellow" }[kind] ?? kind;
}

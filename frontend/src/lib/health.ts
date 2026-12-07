import { formatRaceTime } from "./format";
import type { HealthAssessment, HealthHistoryRow, HealthStatus } from "./types";

/** Status palette (reserved: never used for data series) + text label + icon. */
export const STATUS_STYLE: Record<HealthStatus, { label: string; icon: string; className: string; bar: string }> = {
  ok: { label: "OK", icon: "✓", className: "bg-emerald-700 text-white", bar: "bg-emerald-600" },
  watch: { label: "WATCH", icon: "!", className: "bg-yellow-400 text-black", bar: "bg-yellow-400" },
  warning: { label: "WARNING", icon: "▲", className: "bg-orange-500 text-black", bar: "bg-orange-500" },
  critical: { label: "CRITICAL", icon: "✕", className: "bg-red-600 text-white", bar: "bg-red-600" },
};

/** 4210 -> "1h 10m", 600 -> "10m", 42 -> "42s" */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "-";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m`;
}

export function faultName(fault: string): string {
  return (
    {
      cooling_leak: "Cooling system leak",
      gearbox_bearing: "Gearbox bearing wear",
      brake_disc_fr: "Front-right brake degradation",
      slow_puncture_rl: "Rear-left slow puncture",
      hybrid_battery_overheat: "Hybrid battery overheating",
      sensor_drift_coolant: "Coolant temperature sensor drift",
    }[fault] ?? fault.replaceAll("_", " ")
  );
}

/** One-sentence summary for the engineer. */
export function headline(h: HealthAssessment): string {
  if (h.car_failed) return "Car has stopped - failure occurred.";
  if (h.lap == null) return "Waiting for the first completed lap.";
  const top = h.diagnosis[0];
  switch (h.status) {
    case "ok":
      return `All monitored systems behave as expected (${h.scored_laps} laps assessed).`;
    case "watch":
      return top && top.probability >= 0.5
        ? `Unusual pattern developing - resembles ${faultName(top.fault).toLowerCase()}. Monitoring.`
        : "Unusual pattern developing. Monitoring.";
    case "warning":
    case "critical": {
      if (!top || h.unknown_probability > top.probability)
        return "Anomaly that matches no known failure pattern - inspect the contributing sensors.";
      if (!top.causes_failure)
        return `${faultName(top.fault)} suspected - likely a sensor fault, not a mechanical problem. Verify before acting.`;
      const p = h.prognosis;
      return p
        ? `${faultName(top.fault)} - failure predicted in ${formatDuration(p.ttf_s)} (${formatDuration(p.ttf_low_s)} - ${formatDuration(p.ttf_high_s)}).`
        : `${faultName(top.fault)} suspected (${Math.round(top.probability * 100)}%).`;
    }
  }
}

/** How much earlier the predictive warning came than the first classic threshold alarm. */
export function leadOverClassic(h: HealthAssessment): { aiT: number | null; classicT: number | null; text: string } {
  const aiT = h.episode?.first_warning_t ?? null;
  const classicT = h.classic.first_alarm_t;
  let text: string;
  if (aiT == null) text = "No predictive warning.";
  else if (classicT == null || classicT < (h.episode?.start_t ?? 0) - 3600)
    text = `Predictive warning at ${formatRaceTime(aiT)} - classic thresholds have not alarmed yet.`;
  else if (classicT > aiT)
    text = `Predictive warning ${formatDuration(classicT - aiT)} before the first classic threshold alarm.`;
  else text = `Classic threshold alarm came first (${formatRaceTime(classicT)}).`;
  return { aiT, classicT, text };
}

/**
 * uPlot data for the anomaly score chart: [t, log10 score, log10 watch, log10 alert].
 * Plotted as log10 on a linear axis (whole-decade ticks), so a 1000x range stays readable.
 */
export function scoreChartData(history: HealthHistoryRow[], watch: number, alert: number): (number | null)[][] {
  const rows = history.filter((r) => r.scored);
  const lg = (v: number) => Math.log10(Math.max(v, 1));
  return [
    rows.map((r) => r.t),
    rows.map((r) => (r.score == null ? null : lg(r.score))),
    rows.map(() => lg(watch)),
    rows.map(() => lg(alert)),
  ];
}

/** Tick label for a log10 value: 2 -> "100", 4 -> "10k". */
export function decadeLabel(v: number): string {
  const x = 10 ** v;
  if (x >= 1e6) return `${Math.round(x / 1e6)}M`;
  if (x >= 1e3) return `${Math.round(x / 1e3)}k`;
  return String(Math.round(x));
}

/**
 * uPlot data for the failure forecast: x = race time of the assessment, y = predicted
 * failure race time (with its range). The "now" line y = x shows when the forecast is reached.
 */
export function forecastChartData(history: HealthHistoryRow[]): (number | null)[][] {
  const first = history.findIndex((r) => r.predicted_failure_t != null);
  const rows = first < 0 ? [] : history.slice(Math.max(0, first - 1));
  return [
    rows.map((r) => r.t),
    rows.map((r) => r.predicted_failure_t),
    rows.map((r) => r.predicted_failure_low_t),
    rows.map((r) => r.predicted_failure_high_t),
    rows.map((r) => r.t),
  ];
}

/** Merge consecutive laps with the same non-ok status into [start, end, status] segments. */
export function statusSegments(history: HealthHistoryRow[]): { a: number; b: number; status: HealthStatus }[] {
  const out: { a: number; b: number; status: HealthStatus }[] = [];
  let prevT = 0;
  for (const r of history) {
    if (r.status !== "ok") {
      const last = out.at(-1);
      if (last && last.status === r.status && Math.abs(last.b - prevT) < 1) last.b = r.t;
      else out.push({ a: prevT, b: r.t, status: r.status });
    }
    prevT = r.t;
  }
  return out;
}

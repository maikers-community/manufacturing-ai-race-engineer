import type { ChannelSpec, Gap } from "./types";

/** Race elapsed seconds -> "HH:MM:SS" (hours not wrapped, a 24h race reaches 24:00:00). */
export function formatRaceTime(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return [h, m, sec].map((v) => String(v).padStart(2, "0")).join(":");
}

/** Lap time seconds -> "3:28.756" */
export function formatLapTime(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "-";
  const m = Math.floor(seconds / 60);
  const s = seconds - m * 60;
  return m > 0 ? `${m}:${s.toFixed(3).padStart(6, "0")}` : s.toFixed(3);
}

export function formatGap(gap: Gap | undefined): string {
  if (!gap) return "-";
  if ("laps" in gap) return `+${gap.laps} ${gap.laps === 1 ? "lap" : "laps"}`;
  return `+${gap.seconds.toFixed(1)}s`;
}

export type Level = "ok" | "warn" | "alarm";

/** Same classic threshold logic as the backend (app/sim/channels.py). */
export function thresholdLevel(spec: ChannelSpec | undefined, value: number): Level {
  if (!spec) return "ok";
  if (
    (spec.alarm_high != null && value >= spec.alarm_high) ||
    (spec.alarm_low != null && value <= spec.alarm_low)
  )
    return "alarm";
  if (
    (spec.warn_high != null && value >= spec.warn_high) ||
    (spec.warn_low != null && value <= spec.warn_low)
  )
    return "warn";
  return "ok";
}

export function formatValue(value: number, unit: string): string {
  if (!Number.isFinite(value)) return "-";
  const abs = Math.abs(value);
  const digits = unit === "bar" || unit === "g" ? 2 : abs >= 100 ? 0 : 1;
  return value.toFixed(digits);
}

export const FLAG_STYLES: Record<string, { label: string; className: string }> = {
  GF: { label: "GREEN", className: "bg-green-600 text-white" },
  SF: { label: "SAFETY CAR", className: "bg-yellow-400 text-black" },
  SC: { label: "SAFETY CAR", className: "bg-yellow-400 text-black" },
  FCY: { label: "FULL COURSE YELLOW", className: "bg-yellow-300 text-black" },
  RF: { label: "RED FLAG", className: "bg-red-600 text-white" },
  FF: { label: "CHEQUERED", className: "bg-zinc-100 text-black" },
};

export function flagStyle(flag: string | undefined) {
  return FLAG_STYLES[flag ?? ""] ?? { label: flag ?? "-", className: "bg-zinc-600 text-white" };
}

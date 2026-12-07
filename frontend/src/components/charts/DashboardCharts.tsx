"use client";

import { useMemo, useState } from "react";
import type uPlot from "uplot";
import { AXIS_STYLE, UChart, raceClock } from "@/components/charts/UChart";
import { defaultRivals, lapChartData, recentPace } from "@/lib/laps";
import { formatLapTime } from "@/lib/format";
import type { SeriesBuffer } from "@/lib/series";
import type { ChannelSpec, LapSummary, LapTimes, Standing, WeatherHistory } from "@/lib/types";

const PALETTE = ["#38bdf8", "#f87171", "#fbbf24", "#a78bfa", "#34d399", "#f472b6"];

const line = (label: string, stroke: string, extra: Partial<uPlot.Series> = {}): uPlot.Series => ({
  label,
  stroke,
  width: 1.5,
  points: { show: false },
  ...extra,
});

const constant = (n: number, v: number | null | undefined) =>
  Array.from({ length: n }, () => (v == null ? null : v));

/* ------------------------------------------------------------ live traces */

export function LiveTraceChart({ buffer, version }: { buffer: SeriesBuffer; version: number }) {
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const data = useMemo(() => buffer.toAligned(["speed_kph", "throttle_pct", "brake_pct"]), [buffer, version]);
  return (
    <UChart
      title="Live trace - last 2 min (speed, throttle, brake)"
      testId="chart-trace"
      data={data}
      xTime
      seriesKey="trace"
      height={170}
      scales={{ pct: { range: [0, 105] } }}
      series={[
        line("Speed km/h", "#38bdf8"),
        line("Throttle %", "#22c55e", { scale: "pct", width: 1 }),
        line("Brake %", "#ef4444", { scale: "pct", width: 1 }),
      ]}
      axes={[
        { ...AXIS_STYLE, values: (_u, vals) => vals.map(raceClock) },
        { ...AXIS_STYLE, size: 45 },
        { ...AXIS_STYLE, scale: "pct", side: 1, size: 35, grid: { show: false } },
      ]}
    />
  );
}

/* ------------------------------------------------------------ trend group */

export interface TrendGroup {
  id: string;
  title: string;
  channels: string[];
}

export const TREND_GROUPS: TrendGroup[] = [
  { id: "temps", title: "Temperatures (°C)", channels: ["coolant_temp_c", "engine_oil_temp_c", "gearbox_oil_temp_c", "ers_battery_temp_c"] },
  { id: "press", title: "Pressures (bar)", channels: ["coolant_pressure_bar", "engine_oil_pressure_bar"] },
  { id: "vib", title: "Vibration (g)", channels: ["coolant_pump_vibration_g", "gearbox_vibration_g", "vibration_chassis_g"] },
  { id: "tyres", title: "Tyre pressures (bar)", channels: ["tyre_pressure_fl_bar", "tyre_pressure_fr_bar", "tyre_pressure_rl_bar", "tyre_pressure_rr_bar"] },
  { id: "brakes", title: "Front brake temps (°C)", channels: ["brake_temp_fl_c", "brake_temp_fr_c"] },
  { id: "energy", title: "Virtual energy (%)", channels: ["virtual_energy_pct"] },
];

export function TrendChart({
  buffer,
  version,
  group,
  specs,
}: {
  buffer: SeriesBuffer;
  version: number;
  group: TrendGroup;
  specs: Record<string, ChannelSpec>;
}) {
  const data = useMemo(
    () => buffer.toAligned(group.channels),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [buffer, version, group],
  );
  return (
    <UChart
      title={`${group.title} - last 45 min`}
      testId={`chart-trend-${group.id}`}
      data={data}
      xTime
      seriesKey={`trend-${group.id}`}
      height={170}
      series={group.channels.map((ch, i) => line(specs[ch]?.label ?? ch, PALETTE[i % PALETTE.length]))}
    />
  );
}

/* --------------------------------------------------------------- lap times */

export function LapTimeChart({
  lapTimes,
  standings,
  focus,
}: {
  lapTimes: LapTimes | null;
  standings: Standing[];
  focus: string;
}) {
  const [cleanOnly, setCleanOnly] = useState(true);
  const cars = useMemo(() => defaultRivals(standings, focus), [standings, focus]);
  const key = cars.join(",");
  const data = useMemo(
    () => (lapTimes ? lapChartData(lapTimes, cars, cleanOnly) : [[]]),
    [lapTimes, cars, cleanOnly],
  );
  if (!lapTimes) return <p className="text-sm text-zinc-500">Loading lap times…</p>;
  return (
    <div>
      <div className="mb-1 flex items-center justify-between">
        <span className="text-xs font-semibold text-zinc-300">Lap times - us vs class leader and neighbours</span>
        <label className="flex items-center gap-1 text-[11px] text-zinc-400">
          <input type="checkbox" checked={cleanOnly} onChange={(e) => setCleanOnly(e.target.checked)} />
          green-flag laps only
        </label>
      </div>
      <UChart
        testId="chart-laptimes"
        data={data}
        seriesKey={`laps-${key}`}
        height={190}
        series={cars.map((c, i) =>
          line(`#${c}`, PALETTE[i % PALETTE.length], {
            width: c === focus ? 2.5 : 1.2,
            points: { show: true, size: 3 },
            spanGaps: false,
            value: (_u, v) => (v == null ? "-" : formatLapTime(v)),
          }),
        )}
        axes={[
          { ...AXIS_STYLE },
          { ...AXIS_STYLE, size: 60, values: (_u, vals) => vals.map((v) => formatLapTime(v)) },
        ]}
      />
      <div className="mt-1 flex flex-wrap gap-3 text-[11px] text-zinc-400">
        {cars.map((c) => {
          const p = recentPace(lapTimes, c);
          return (
            <span key={c}>
              #{c} last-5 avg: <b className="text-zinc-200">{p ? formatLapTime(p) : "-"}</b>
            </span>
          );
        })}
      </div>
    </div>
  );
}

/* ---------------------------------------------------------- per-lap trends */

export const LAP_TREND_OPTIONS = [
  "coolant_temp_c",
  "coolant_pressure_bar",
  "coolant_pump_vibration_g",
  "engine_oil_temp_c",
  "gearbox_oil_temp_c",
  "gearbox_vibration_g",
  "ers_battery_temp_c",
  "brake_temp_fr_c",
  "tyre_pressure_rl_bar",
  "vibration_chassis_g",
  "tyre_wear_pct",
  "virtual_energy_pct",
];

export function LapTrendChart({ laps, specs }: { laps: LapSummary[]; specs: Record<string, ChannelSpec> }) {
  const [ch, setCh] = useState("coolant_pressure_bar");
  const spec = specs[ch];
  const data = useMemo(() => {
    const xs = laps.map((l) => l.lap);
    const ys = laps.map((l) => l.channels[ch] ?? null);
    const warn = spec?.warn_high ?? spec?.warn_low;
    const alarm = spec?.alarm_high ?? spec?.alarm_low;
    return [xs, ys, constant(xs.length, warn), constant(xs.length, alarm)];
  }, [laps, ch, spec]);
  return (
    <div>
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-zinc-300">Per-lap sensor trend (#focus car)</span>
        <select
          aria-label="Lap trend channel"
          className="rounded bg-zinc-800 px-1 py-0.5 text-[11px]"
          value={ch}
          onChange={(e) => setCh(e.target.value)}
        >
          {LAP_TREND_OPTIONS.map((o) => (
            <option key={o} value={o}>
              {specs[o]?.label ?? o}
            </option>
          ))}
        </select>
      </div>
      <UChart
        testId="chart-laptrend"
        data={data}
        seriesKey={`laptrend-${ch}`}
        height={190}
        series={[
          line(`${spec?.label ?? ch} (per lap)`, "#38bdf8", { points: { show: true, size: 3 } }),
          line("warn", "#f59e0b", { dash: [4, 4], width: 1 }),
          line("alarm", "#ef4444", { dash: [4, 4], width: 1 }),
        ]}
      />
    </div>
  );
}

/* ----------------------------------------------------------------- weather */

export function WeatherChart({ weather }: { weather: WeatherHistory | null }) {
  const data = useMemo(
    () =>
      weather
        ? [weather.t, weather.air_temp_c, weather.track_temp_c, weather.rain_intensity]
        : [[], [], [], []],
    [weather],
  );
  return (
    <UChart
      title="Weather (real trackside data)"
      testId="chart-weather"
      data={data}
      xTime
      seriesKey="weather"
      height={170}
      scales={{ rain: { range: [0, 10] } }}
      series={[
        line("Air °C", "#a1a1aa"),
        line("Track °C", "#f97316"),
        line("Rain intensity", "#38bdf8", { scale: "rain", fill: "rgba(56,189,248,0.35)", width: 1 }),
      ]}
      axes={[
        { ...AXIS_STYLE, values: (_u, vals) => vals.map(raceClock) },
        { ...AXIS_STYLE, size: 40 },
        { ...AXIS_STYLE, scale: "rain", side: 1, size: 30, grid: { show: false } },
      ]}
    />
  );
}

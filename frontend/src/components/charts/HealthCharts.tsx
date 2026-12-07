"use client";

import { useMemo } from "react";
import type uPlot from "uplot";
import { AXIS_STYLE, UChart, raceClock } from "@/components/charts/UChart";
import { decadeLabel, forecastChartData, scoreChartData } from "@/lib/health";
import type { HealthAssessment } from "@/lib/types";

const line = (label: string, stroke: string, extra: Partial<uPlot.Series> = {}): uPlot.Series => ({
  label,
  stroke,
  width: 1.5,
  points: { show: false },
  ...extra,
});

/** Per-lap anomaly score (log scale) against the learned watch / alert thresholds. */
export function AnomalyScoreChart({ health }: { health: HealthAssessment | null }) {
  const data = useMemo(
    () =>
      health?.history
        ? scoreChartData(health.history, health.anomaly.watch, health.anomaly.alert)
        : [[], [], [], []],
    [health],
  );
  return (
    <UChart
      title="Anomaly score per lap (log) vs learned thresholds"
      testId="chart-anomaly"
      data={data}
      xTime
      seriesKey="anomaly"
      height={180}
      scales={{ y: { range: (_u, _min, max) => [0, Math.max(4, Math.ceil(max))] } }}
      series={[
        line("Score", "#e4e4e7", { width: 2, value: (_u, v) => (v == null ? "-" : decadeLabel(v)) }),
        line("Watch", "#facc15", { dash: [4, 4], width: 1, value: (_u, v) => (v == null ? "-" : decadeLabel(v)) }),
        line("Alert", "#f97316", { dash: [6, 3], width: 1, value: (_u, v) => (v == null ? "-" : decadeLabel(v)) }),
      ]}
      axes={[
        { ...AXIS_STYLE, values: (_u, vals) => vals.map(raceClock) },
        {
          ...AXIS_STYLE,
          size: 50,
          // one tick per decade: 1, 10, 100, 1k, ...
          splits: (_u, _ax, min, max) =>
            Array.from({ length: Math.floor(max) - Math.ceil(min) + 1 }, (_, i) => Math.ceil(min) + i),
          values: (_u, vals) => vals.map(decadeLabel),
        },
      ]}
    />
  );
}

/**
 * How the predicted failure time evolves lap by lap, with its uncertainty range.
 * The dotted "now" line is the race clock: where the forecast meets it, the part fails.
 */
export function FailureForecastChart({ health }: { health: HealthAssessment | null }) {
  const data = useMemo(() => (health?.history ? forecastChartData(health.history) : [[], [], [], [], []]), [health]);
  const empty = data[0].length === 0;
  return (
    <div className="relative">
      <UChart
        title="Failure forecast - predicted failure time"
        testId="chart-forecast"
        data={data}
        xTime
        seriesKey="forecast"
        height={180}
        series={[
          line("Predicted", "#f87171", { width: 2 }),
          line("Earliest", "#f87171", { dash: [3, 3], width: 1 }),
          line("Latest", "#f87171", { dash: [3, 3], width: 1 }),
          line("Now", "#71717a", { dash: [1, 3], width: 1 }),
        ]}
        axes={[
          { ...AXIS_STYLE, values: (_u, vals) => vals.map(raceClock) },
          { ...AXIS_STYLE, size: 50, values: (_u, vals) => vals.map(raceClock) },
        ]}
      />
      {empty && (
        <div className="pointer-events-none absolute inset-0 top-6 flex items-center justify-center text-xs text-zinc-500">
          No failure predicted
        </div>
      )}
    </div>
  );
}

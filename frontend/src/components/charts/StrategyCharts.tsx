"use client";

import { useMemo } from "react";
import { AXIS_STYLE, UChart, raceClock } from "@/components/charts/UChart";
import { outlookChartData } from "@/lib/strategy";
import type { StrategyAssessment } from "@/lib/types";

/**
 * Next 3 hours: chance that a new safety car / FCY has started by then (cumulative), and
 * chance that it is raining then (forecast feed). Both are probabilities: one axis.
 */
export function OutlookChart({ strategy }: { strategy: StrategyAssessment | null }) {
  const data = useMemo(() => outlookChartData(strategy), [strategy]);
  return (
    <UChart
      title="Outlook - next 3 h (%)"
      testId="chart-outlook"
      data={data}
      xTime
      seriesKey="outlook"
      height={180}
      scales={{ y: { range: [0, 100] } }}
      series={[
        { label: "New SC/FCY by then", stroke: "#f59e0b", width: 2, points: { show: false } },
        { label: "Rain then", stroke: "#38bdf8", width: 2, points: { show: false } },
      ]}
      axes={[
        { ...AXIS_STYLE, values: (_u, vals) => vals.map(raceClock) },
        { ...AXIS_STYLE, size: 40, values: (_u, vals) => vals.map((v) => `${v}%`) },
      ]}
    />
  );
}

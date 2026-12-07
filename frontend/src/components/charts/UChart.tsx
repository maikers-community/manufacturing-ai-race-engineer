"use client";

import { useEffect, useRef } from "react";
import type uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

export interface UChartProps {
  title?: string;
  data: (number | null)[][];
  /** Series after the x series. Changing `seriesKey` rebuilds the chart. */
  series: uPlot.Series[];
  seriesKey: string;
  axes?: uPlot.Axis[];
  scales?: uPlot.Scales;
  height?: number;
  xTime?: boolean; // x values are race seconds -> format as H:MM
  hooks?: uPlot.Hooks.Arrays;
  testId?: string;
}

const AXIS_STYLE = {
  stroke: "#a1a1aa",
  grid: { stroke: "#27272a", width: 1 },
  ticks: { stroke: "#3f3f46", width: 1 },
  font: "11px system-ui",
};

export function raceClock(v: number): string {
  const h = Math.floor(v / 3600);
  const m = Math.floor((v % 3600) / 60);
  return `${h}:${String(m).padStart(2, "0")}`;
}

/** Thin React wrapper around uPlot (loaded only in the browser). */
export function UChart({
  title,
  data,
  series,
  seriesKey,
  axes,
  scales,
  height = 180,
  xTime = false,
  hooks,
  testId,
}: UChartProps) {
  const wrap = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const dataRef = useRef(data);

  // keep the latest data for (re)creation; declared first so it runs before the effects below
  useEffect(() => {
    dataRef.current = data;
  }, [data]);

  // (re)create when the series layout changes
  useEffect(() => {
    let cancelled = false;
    let ro: ResizeObserver | null = null;
    (async () => {
      const { default: UPlot } = await import("uplot");
      if (cancelled || !wrap.current) return;
      const width = wrap.current.clientWidth || 400;
      const opts: uPlot.Options = {
        width,
        height,
        legend: { show: true, live: true },
        cursor: { drag: { x: false, y: false } },
        scales: { x: { time: false }, ...(scales ?? {}) },
        series: [
          { label: xTime ? "race time" : "lap", value: (_u, v) => (v == null ? "-" : xTime ? raceClock(v) : String(v)) },
          ...series,
        ],
        axes: axes ?? [
          { ...AXIS_STYLE, values: xTime ? (_u, vals) => vals.map(raceClock) : undefined },
          { ...AXIS_STYLE, size: 50 },
        ],
        hooks,
      };
      plot.current = new UPlot(opts, dataRef.current as uPlot.AlignedData, wrap.current);
      ro = new ResizeObserver(() => {
        if (plot.current && wrap.current)
          plot.current.setSize({ width: wrap.current.clientWidth, height });
      });
      ro.observe(wrap.current);
    })();
    return () => {
      cancelled = true;
      ro?.disconnect();
      plot.current?.destroy();
      plot.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seriesKey, height, xTime]);

  // push new data without rebuilding
  useEffect(() => {
    plot.current?.setData(data as uPlot.AlignedData);
  }, [data]);

  return (
    <div className="min-w-0" data-testid={testId}>
      {title && <div className="mb-1 text-xs font-semibold text-zinc-300">{title}</div>}
      <div ref={wrap} className="uchart w-full" />
    </div>
  );
}

export { AXIS_STYLE };

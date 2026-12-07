import type { LapTimes, Standing } from "./types";

/**
 * Build uPlot aligned data for a lap-time chart: x = lap number, one series per car.
 * Pit laps, neutralised laps (safety car / FCY) and 107% outliers are blanked when
 * `cleanOnly` is set, so the chart shows true racing pace.
 */
export function lapChartData(
  lt: LapTimes,
  cars: string[],
  cleanOnly = true,
): (number | null)[][] {
  const maxLap = Math.max(0, ...cars.map((c) => lt.cars[c]?.laps.at(-1) ?? 0));
  const xs = Array.from({ length: maxLap }, (_, i) => i + 1);
  const series = cars.map((car) => {
    const d = lt.cars[car];
    const ys: (number | null)[] = xs.map(() => null);
    if (!d) return ys;
    d.laps.forEach((lap, i) => {
      const neutral = d.flag[i] !== "GF";
      if (cleanOnly && (d.pit[i] || neutral || lap === 1)) return;
      ys[lap - 1] = d.lap_time_s[i];
    });
    if (cleanOnly) {
      // laps that crossed the line under green can still contain slow zones or the start
      // of a safety car: drop anything slower than 107% of the car's median clean lap
      const vals = ys.filter((v): v is number => v != null).sort((a, b) => a - b);
      if (vals.length) {
        const limit = vals[Math.floor(vals.length / 2)] * 1.07;
        ys.forEach((v, i) => {
          if (v != null && v > limit) ys[i] = null;
        });
      }
    }
    return ys;
  });
  return [xs, ...series];
}

/** Default comparison set: our car, the class leader, and the cars directly ahead/behind. */
export function defaultRivals(standings: Standing[], focus: string): string[] {
  const focusRow = standings.find((s) => s.car === focus);
  if (!focusRow) return [focus];
  const cls = standings
    .filter((s) => s.class === focusRow.class)
    .sort((a, b) => a.class_position - b.class_position);
  const i = cls.findIndex((s) => s.car === focus);
  const picks = [focus, cls[0]?.car, cls[i - 1]?.car, cls[i + 1]?.car].filter(
    (c): c is string => !!c,
  );
  return [...new Set(picks)];
}

/** Average of a car's last `n` clean (green, non-pit) laps, or null. */
export function recentPace(lt: LapTimes, car: string, n = 5): number | null {
  const d = lt.cars[car];
  if (!d) return null;
  const clean: number[] = [];
  for (let i = d.laps.length - 1; i >= 0 && clean.length < n; i--) {
    if (!d.pit[i] && d.flag[i] === "GF" && d.laps[i] > 1) clean.push(d.lap_time_s[i]);
  }
  if (!clean.length) return null;
  return clean.reduce((a, b) => a + b, 0) / clean.length;
}

/** Group consecutive non-green laps of one car into [startLap, endLap] ranges. */
export function neutralisedRanges(lt: LapTimes, car: string): [number, number][] {
  const d = lt.cars[car];
  if (!d) return [];
  const out: [number, number][] = [];
  d.laps.forEach((lap, i) => {
    if (d.flag[i] === "GF" || d.flag[i] === "FF") return;
    const last = out.at(-1);
    if (last && last[1] === lap - 1) last[1] = lap;
    else out.push([lap, lap]);
  });
  return out;
}

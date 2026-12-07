import { describe, expect, it } from "vitest";
import {
  decadeLabel,
  forecastChartData,
  formatDuration,
  headline,
  leadOverClassic,
  scoreChartData,
  statusSegments,
} from "./health";
import { baseHealth } from "./testFixtures";
import type { HealthHistoryRow } from "./types";

const row = (t: number, status: HealthHistoryRow["status"], extra: Partial<HealthHistoryRow> = {}): HealthHistoryRow => ({
  lap: Math.round(t / 210), t, scored: true, score: 20, status, top_fault: null, top_probability: null,
  predicted_failure_t: null, predicted_failure_low_t: null, predicted_failure_high_t: null, classic: "ok", ...extra,
});

const cooling = {
  fault: "cooling_leak", component: "cooling_system", description: "", failure_mode: "Engine overheat",
  causes_failure: true, probability: 0.99, explained: 0.97, severity: 0.2,
};

describe("formatDuration", () => {
  it("formats seconds, minutes, hours", () => {
    expect(formatDuration(42)).toBe("42s");
    expect(formatDuration(600)).toBe("10m");
    expect(formatDuration(4210)).toBe("1h 10m");
    expect(formatDuration(null)).toBe("-");
    expect(formatDuration(-5)).toBe("0s");
  });
});

describe("headline", () => {
  it("summarises each state", () => {
    expect(headline(baseHealth())).toMatch(/80 laps assessed/);
    expect(headline(baseHealth({ lap: null }))).toMatch(/first completed lap/);
    expect(headline(baseHealth({ status: "watch", diagnosis: [cooling] }))).toMatch(/cooling system leak/i);
    const warn = baseHealth({
      status: "critical",
      diagnosis: [cooling],
      prognosis: {
        fault: "cooling_leak", failure_mode: "Engine overheat", predicted_failure_t: 27000,
        predicted_failure_low_t: 26500, predicted_failure_high_t: 27600, ttf_s: 4000, ttf_low_s: 3500,
        ttf_high_s: 4600, onset_estimate_t: 19800, severity: 0.2, based_on_laps: 30,
      },
    });
    expect(headline(warn)).toBe("Cooling system leak - failure predicted in 1h 06m (58m - 1h 16m).");
    const sensor = baseHealth({ status: "warning", diagnosis: [{ ...cooling, fault: "sensor_drift_coolant", causes_failure: false }] });
    expect(headline(sensor)).toMatch(/sensor fault, not a mechanical problem/);
    const unknown = baseHealth({ status: "warning", diagnosis: [{ ...cooling, probability: 0.2 }], unknown_probability: 0.7 });
    expect(headline(unknown)).toMatch(/no known failure pattern/);
    expect(headline(baseHealth({ car_failed: true }))).toMatch(/stopped/);
  });
});

describe("leadOverClassic", () => {
  it("reports how much earlier the AI warned", () => {
    const h = baseHealth({
      status: "warning",
      episode: { start_t: 21000, first_warning_t: 22000, first_critical_t: null },
      classic: { level: "alarm", channels: [], first_warn_t: 25000, first_alarm_t: 26300 },
    });
    expect(leadOverClassic(h).text).toBe("Predictive warning 1h 11m before the first classic threshold alarm.");
    const noClassic = baseHealth({ status: "warning", episode: { start_t: 21000, first_warning_t: 22000, first_critical_t: null } });
    expect(leadOverClassic(noClassic).text).toMatch(/have not alarmed yet/);
  });
});

describe("chart data", () => {
  const hist = [
    row(1000, "ok", { scored: false, score: null }),
    row(1210, "ok", { score: 0.2 }),
    row(1420, "watch", { score: 700 }),
    row(1630, "warning", { score: 1500, predicted_failure_t: 9000, predicted_failure_low_t: 8000, predicted_failure_high_t: 9500 }),
    row(1840, "critical", { score: 3000, predicted_failure_t: 8800, predicted_failure_low_t: 8500, predicted_failure_high_t: 9000 }),
  ];

  it("score chart skips unscored laps and plots log10 (floored at 1)", () => {
    const d = scoreChartData(hist, 500, 1000);
    expect(d[0]).toEqual([1210, 1420, 1630, 1840]);
    expect(d[1][0]).toBe(0);
    expect(d[1][3]).toBeCloseTo(Math.log10(3000));
    expect(d[3]).toEqual([3, 3, 3, 3]);
    expect(decadeLabel(2)).toBe("100");
    expect(decadeLabel(4)).toBe("10k");
    expect(decadeLabel(6)).toBe("1M");
  });

  it("forecast chart starts one lap before the first prediction and includes a now line", () => {
    const d = forecastChartData(hist);
    expect(d[0]).toEqual([1420, 1630, 1840]);
    expect(d[1]).toEqual([null, 9000, 8800]);
    expect(d[2]).toEqual([null, 8000, 8500]);
    expect(d[4]).toEqual(d[0]);
    expect(forecastChartData([row(1, "ok")])[0]).toEqual([]);
  });

  it("status segments merge consecutive laps of the same status", () => {
    const segs = statusSegments([...hist, row(2050, "critical"), row(2260, "ok")]);
    expect(segs).toEqual([
      { a: 1210, b: 1420, status: "watch" },
      { a: 1420, b: 1630, status: "warning" },
      { a: 1630, b: 2050, status: "critical" },
    ]);
  });
});

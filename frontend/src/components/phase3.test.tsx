import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { HealthAssessment, SessionInfo } from "@/lib/types";
import { baseHealth } from "@/lib/testFixtures";

const chartProps: Record<string, { data: (number | null)[][] }> = {};
vi.mock("@/components/charts/UChart", () => ({
  UChart: (p: { testId?: string; data: (number | null)[][] }) => {
    chartProps[p.testId ?? "?"] = p;
    return <div data-testid={p.testId} />;
  },
  AXIS_STYLE: {},
  raceClock: (v: number) => String(v),
}));

import { HealthPanel } from "./HealthPanel";
import { RaceTimeline } from "./RaceTimeline";
import { AnomalyScoreChart, FailureForecastChart } from "./charts/HealthCharts";

afterEach(cleanup);

const critical: HealthAssessment = baseHealth({
  status: "critical",
  anomaly: { score: 40000, watch: 500, alert: 1000 },
  diagnosis: [
    { fault: "cooling_leak", component: "cooling_system", description: "leak", failure_mode: "Engine overheat - car stops on track", causes_failure: true, probability: 0.97, explained: 0.98, severity: 0.6 },
    { fault: "sensor_drift_coolant", component: "sensor", description: "", failure_mode: "", causes_failure: false, probability: 0.02, explained: 0.3, severity: 0.1 },
  ],
  unknown_probability: 0.01,
  prognosis: {
    fault: "cooling_leak", failure_mode: "Engine overheat - car stops on track", predicted_failure_t: 27000,
    predicted_failure_low_t: 26600, predicted_failure_high_t: 27500, ttf_s: 1500, ttf_low_s: 1100, ttf_high_s: 2000,
    onset_estimate_t: 19900, severity: 0.6, based_on_laps: 30,
  },
  contributors: [
    { channel: "coolant_pressure_bar", label: "Coolant pressure", unit: "bar", actual: 1.45, expected: 2.1, z: -120.5 },
    { channel: "coolant_temp_c", label: "Coolant temperature", unit: "°C", actual: 108, expected: 91, z: 80.2 },
  ],
  episode: { start_t: 21700, first_warning_t: 22480, first_critical_t: 25300 },
  classic: { level: "warn", channels: ["coolant_pressure_bar"], first_warn_t: 25000, first_alarm_t: null },
  history: [
    { lap: 99, t: 22480, scored: true, score: 1500, status: "warning", top_fault: "cooling_leak", top_probability: 0.99, predicted_failure_t: 28900, predicted_failure_low_t: 27000, predicted_failure_high_t: 29500, classic: "ok" },
    { lap: 100, t: 22700, scored: true, score: 3000, status: "critical", top_fault: "cooling_leak", top_probability: 0.99, predicted_failure_t: 27100, predicted_failure_low_t: 26600, predicted_failure_high_t: 27500, classic: "ok" },
  ],
});

describe("HealthPanel", () => {
  it("shows status, prognosis, diagnosis, explanation and classic comparison", () => {
    render(<HealthPanel health={critical} />);
    expect(screen.getByTestId("health-status").dataset.status).toBe("critical");
    expect(screen.getByTestId("health-status").textContent).toContain("CRITICAL"); // never colour alone
    expect(screen.getByTestId("health-prognosis").textContent).toContain("in 25m");
    expect(screen.getByTestId("health-prognosis").textContent).toContain("Engine overheat");
    expect(screen.getByTestId("health-diagnosis").textContent).toContain("Cooling system leak");
    expect(screen.getByTestId("health-diagnosis").textContent).toContain("97%");
    expect(screen.getByTestId("health-diagnosis").textContent).toContain("(sensor)");
    expect(screen.getByTestId("health-contributors").textContent).toContain("Coolant pressure");
    expect(screen.getByTestId("health-contributors").textContent).toContain("-120.5");
    expect(screen.getByTestId("health-classic").textContent).toMatch(/have not alarmed yet/);
    expect(screen.getByTestId("health-classic").textContent).toContain("wec-2023-le-mans-race");
  });

  it("drops the forecast once the car has failed", () => {
    render(<HealthPanel health={{ ...critical, car_failed: true }} />);
    expect(screen.queryByTestId("health-prognosis")).toBeNull();
    expect(screen.getByTestId("health-headline").textContent).toMatch(/stopped/);
  });

  it("is quiet when healthy", () => {
    render(<HealthPanel health={baseHealth()} />);
    expect(screen.getByTestId("health-status").dataset.status).toBe("ok");
    expect(screen.queryByTestId("health-prognosis")).toBeNull();
    expect(screen.queryByTestId("health-diagnosis")).toBeNull();
    expect(screen.queryByTestId("health-contributors")).toBeNull();
  });

  it("handles no data yet", () => {
    render(<HealthPanel health={null} />);
    expect(screen.getByText(/loading/i)).toBeTruthy();
  });
});

describe("health charts", () => {
  it("feed per-lap score and forecast to the chart", () => {
    render(<AnomalyScoreChart health={critical} />);
    expect(chartProps["chart-anomaly"].data[1].map((v) => 10 ** (v as number))).toEqual([1500, 3000].map((v) => expect.closeTo(v, 6)));
    render(<FailureForecastChart health={critical} />);
    expect(chartProps["chart-forecast"].data[1]).toEqual([28900, 27100]);
    expect(screen.queryByText("No failure predicted")).toBeNull();
  });

  it("forecast chart says when nothing is predicted", () => {
    render(<FailureForecastChart health={baseHealth()} />);
    expect(screen.getByText("No failure predicted")).toBeTruthy();
  });
});

describe("RaceTimeline health strip", () => {
  const info = { duration_s: 86400, flag_periods: [{ t: 0, flag: "GF", name: "GREEN" }] } as unknown as SessionInfo;
  it("shows past non-ok statuses only", () => {
    const { rerender } = render(<RaceTimeline info={info} t={22600} laps={[]} weather={null} health={critical.history} />);
    expect(screen.getAllByTestId("tl-health-seg")).toHaveLength(1); // the 22700 lap is still in the future
    rerender(<RaceTimeline info={info} t={23000} laps={[]} weather={null} health={critical.history} />);
    expect(screen.getAllByTestId("tl-health-seg")).toHaveLength(2);
  });
});

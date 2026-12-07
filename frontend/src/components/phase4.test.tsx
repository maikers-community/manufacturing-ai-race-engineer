import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { baseStrategy } from "@/lib/testFixtures";

const chartProps: Record<string, { data: (number | null)[][]; series: { label?: string }[] }> = {};
vi.mock("@/components/charts/UChart", () => ({
  UChart: (p: { testId?: string; data: (number | null)[][]; series: { label?: string }[] }) => {
    chartProps[p.testId ?? "?"] = p;
    return <div data-testid={p.testId} />;
  },
  AXIS_STYLE: {},
  raceClock: (v: number) => String(v),
}));

import { RaceOutlook, RivalTable, StrategyPanel } from "./StrategyPanel";
import { OutlookChart } from "./charts/StrategyCharts";

afterEach(cleanup);

describe("StrategyPanel", () => {
  it("shows the call, why, the options and the assumptions", () => {
    render(<StrategyPanel strategy={baseStrategy()} />);
    const action = screen.getByTestId("strategy-action");
    expect(action.dataset.action).toBe("BOX_NOW");
    expect(action.textContent).toContain("BOX THIS LAP");
    expect(screen.getByTestId("strategy-headline").textContent).toContain("+29s");
    expect(screen.getByText(/confidence 82%/).textContent).toContain("Advisory only");
    expect(screen.getByTestId("strategy-reasons").textContent).toContain("~21s instead of ~68s");
    const table = screen.getByTestId("strategy-options");
    expect(table.textContent).toContain("Stay out - box lap 56");
    expect(table.textContent).toContain("+29s");
    expect(table.textContent).toContain("80%");
    expect(table.querySelector("[data-chosen]")?.textContent).toContain("★ Box this lap");
    expect(screen.getByTestId("strategy-assumptions").textContent).toContain("wec-2023-le-mans-race");
  });

  it("handles no decision (car retired) and loading", () => {
    const { rerender } = render(<StrategyPanel strategy={null} />);
    expect(screen.getByText(/loading/)).toBeTruthy();
    rerender(
      <StrategyPanel
        strategy={baseStrategy({
          options: [],
          recommendation: { action: "NONE", headline: "Our car is out of the race.", confidence: null, reasons: [] },
        })}
      />,
    );
    expect(screen.getByTestId("strategy-action").textContent).toContain("NO DECISION");
    expect(screen.queryByTestId("strategy-options")).toBeNull();
  });
});

describe("RaceOutlook and RivalTable", () => {
  it("prices the stop under the current flag and shows the odds", () => {
    render(<RaceOutlook strategy={baseStrategy()} />);
    expect(screen.getByTestId("outlook-pitloss").textContent).toContain("Pit loss now · FCY");
    expect(screen.getByTestId("outlook-pitloss").textContent).toContain("21s");
    expect(screen.getByTestId("outlook-neutral").textContent).toContain("FCY running");
    expect(screen.getByTestId("outlook-neutral").textContent).toContain("~5 min left");
    expect(screen.getByTestId("outlook-rain").textContent).toContain("5%");
    expect(screen.getByTestId("outlook-energy").textContent).toContain("2.4 laps");
  });

  it("lists rivals around us with predicted stops", () => {
    render(<RivalTable strategy={baseStrategy()} />);
    const t = screen.getByTestId("rival-table");
    expect(t.textContent).toContain("#50");
    expect(t.textContent).toContain("us");
    expect(t.textContent).toContain("in pit lane");
    expect(t.textContent).toContain("lap 56–58");
    expect(t.textContent).not.toContain("#99"); // retired
  });
});

describe("OutlookChart", () => {
  it("plots both probabilities on one 0-100% axis", () => {
    render(<OutlookChart strategy={baseStrategy()} />);
    const p = chartProps["chart-outlook"];
    expect(p.data[1]).toEqual([100, 100, 8]);
    expect(p.series.map((s) => s.label)).toEqual(["New SC/FCY by then", "Rain then"]);
  });
});

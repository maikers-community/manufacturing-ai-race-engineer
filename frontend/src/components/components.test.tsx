import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { ChannelGrid } from "./ChannelGrid";
import { EventLog } from "./EventLog";
import { StandingsTable } from "./StandingsTable";
import type { ChannelSpec, Standing } from "@/lib/types";

afterEach(cleanup);

const spec = (name: string, extra: Partial<ChannelSpec> = {}): ChannelSpec => ({
  name,
  unit: "°C",
  group: "engine",
  label: name,
  warn_low: null,
  warn_high: null,
  alarm_low: null,
  alarm_high: null,
  ...extra,
});

describe("ChannelGrid", () => {
  it("renders values with threshold levels", () => {
    const specs = [spec("coolant_temp_c", { warn_high: 105, alarm_high: 115 }), spec("oil", { warn_high: 128 })];
    render(<ChannelGrid specs={specs} channels={{ coolant_temp_c: 117.2, oil: 110 }} />);
    expect(screen.getByTestId("ch-coolant_temp_c").dataset.level).toBe("alarm");
    expect(screen.getByTestId("ch-oil").dataset.level).toBe("ok");
    expect(screen.getByText("117")).toBeTruthy();
  });
  it("shows waiting text without data", () => {
    render(<ChannelGrid specs={[]} channels={null} />);
    expect(screen.getByText(/Waiting for telemetry/)).toBeTruthy();
  });
});

const row = (car: string, cls: string, pos: number, extra: Partial<Standing> = {}): Standing => ({
  position: pos,
  class_position: pos,
  car,
  class: cls,
  team: `Team ${car}`,
  manufacturer: "X",
  laps: 100,
  status: "running",
  in_pit: false,
  gap_to_leader: null,
  gap_to_class_leader: null,
  interval: null,
  last_lap_s: 210.5,
  pit_stops: 3,
  driver: "D",
  stint_laps: 4,
  lap_progress: 0.3,
  track_distance_m: 1000,
  ...extra,
});

describe("StandingsTable", () => {
  const standings = [
    row("50", "HYPERCAR", 1),
    row("6", "HYPERCAR", 2, { gap_to_leader: { seconds: 12.34 }, gap_to_class_leader: { seconds: 12.34 }, in_pit: true }),
    row("91", "LMGT3", 3, { class_position: 1, gap_to_leader: { laps: 9 } }),
  ];
  it("filters by class and highlights the focus car", () => {
    render(<StandingsTable standings={standings} focusCar="6" classFilter="HYPERCAR" />);
    expect(screen.queryByTestId("row-91")).toBeNull();
    const focus = screen.getByTestId("row-6");
    expect(focus.className).toContain("bg-red-950");
    expect(focus.textContent).toContain("+12.3s");
    expect(focus.textContent).toContain("PIT");
  });
  it("shows all classes with lap gaps", () => {
    render(<StandingsTable standings={standings} />);
    expect(screen.getByTestId("row-91").textContent).toContain("+9 laps");
  });
});

describe("EventLog", () => {
  it("renders events with race time", () => {
    render(
      <EventLog
        events={[{ t: 27000, type: "failure", car: "6", message: "#6 FAILURE: Engine overheat", data: {} }]}
        focusCar="6"
      />,
    );
    expect(screen.getByText(/07:30:00/)).toBeTruthy();
    expect(screen.getByText(/Engine overheat/)).toBeTruthy();
  });
  it("handles empty list", () => {
    render(<EventLog events={[]} />);
    expect(screen.getByText("No events yet.")).toBeTruthy();
  });
});

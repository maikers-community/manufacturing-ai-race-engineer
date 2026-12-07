import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChannelSpec, Frame, LapSummary, SessionInfo, Standing, TrackInfo } from "@/lib/types";

// capture what the chart wrapper receives instead of drawing on canvas
const chartProps: Record<string, { data: (number | null)[][]; series: { label?: string }[] }> = {};
vi.mock("@/components/charts/UChart", () => ({
  UChart: (p: { testId?: string; data: (number | null)[][]; series: { label?: string }[] }) => {
    chartProps[p.testId ?? "?"] = p;
    return <div data-testid={p.testId} />;
  },
  AXIS_STYLE: {},
  raceClock: (v: number) => String(v),
}));

import { CarPanel } from "./CarPanel";
import { RaceTimeline } from "./RaceTimeline";
import { TimingTower } from "./TimingTower";
import { TrackMap } from "./TrackMap";
import { LapTrendChart } from "./charts/DashboardCharts";

afterEach(cleanup);

const track: TrackInfo = {
  id: "t",
  name: "Test Ring",
  length_m: 400,
  sector_bounds_m: [100, 250],
  centerline: [
    [0, 0, 0, 200],
    [100, 0, 100, 200],
    [100, 100, 200, 100],
    [0, 100, 300, 150],
  ],
  labels: [{ name: "Virage de Mulsanne", dist_m: 150 }, { name: "Unimportant", dist_m: 50 }],
  pit_lane: [[[0, -5], [50, -5]]],
  attribution: "Map data © OpenStreetMap contributors (ODbL)",
};

const st = (car: string, cls: string, extra: Partial<Standing> = {}): Standing => ({
  position: 1, class_position: 1, car, class: cls, team: `T${car}`, manufacturer: "M",
  laps: 10, status: "running", in_pit: false, gap_to_leader: null, gap_to_class_leader: null,
  interval: null, last_lap_s: 210, pit_stops: 1, driver: "D", stint_laps: 2,
  lap_progress: 0.5, track_distance_m: 120, ...extra,
});

describe("TrackMap", () => {
  it("draws cars, highlights focus, lists cars in pit", () => {
    render(
      <TrackMap
        track={track}
        standings={[st("6", "HYPERCAR"), st("7", "HYPERCAR"), st("91", "LMGT3", { in_pit: true }), st("99", "LMP2", { status: "retired", track_distance_m: null })]}
        focusCar="6"
        flag="GF"
      />,
    );
    expect(screen.getByTestId("car-6")).toBeTruthy();
    expect(screen.getByTestId("car-7")).toBeTruthy();
    expect(screen.queryByTestId("car-91")).toBeNull(); // in pit -> not on track
    expect(screen.queryByTestId("car-99")).toBeNull(); // retired
    expect(screen.getByTestId("in-pit").textContent).toContain("#91");
    expect(screen.getByText("Mulsanne")).toBeTruthy(); // major corner label, prefix stripped
    expect(screen.queryByText("Unimportant")).toBeNull();
    expect(screen.getByText(/OpenStreetMap/)).toBeTruthy();
    expect(screen.queryByText("SAFETY CAR")).toBeNull();
  });

  it("shows safety car banner", () => {
    render(<TrackMap track={track} standings={[]} flag="SF" />);
    expect(screen.getByText("SAFETY CAR")).toBeTruthy();
  });

  it("handles missing track", () => {
    render(<TrackMap track={null} standings={[]} />);
    expect(screen.getByText(/Loading track/)).toBeTruthy();
  });
});

const specs: ChannelSpec[] = [
  { name: "tyre_pressure_rl_bar", unit: "bar", group: "tyres", label: "Tyre pressure RL", warn_low: 1.6, warn_high: 2.3, alarm_low: 1.3, alarm_high: null },
  { name: "coolant_pressure_bar", unit: "bar", group: "engine", label: "Coolant pressure", warn_low: 1.6, warn_high: null, alarm_low: 1.2, alarm_high: null },
];

const channels: Record<string, number> = {
  speed_kph: 301.4, gear: 7, rpm: 8500, ers_soc_pct: 55, throttle_pct: 100, brake_pct: 0,
  virtual_energy_pct: 42, tyre_wear_pct: 15,
};
for (const w of ["fl", "fr", "rl", "rr"]) {
  channels[`tyre_temp_${w}_c`] = 90;
  channels[`tyre_pressure_${w}_bar`] = w === "rl" ? 1.2 : 1.9;
  channels[`brake_temp_${w}_c`] = 400;
  channels[`brake_pad_${w}_mm`] = 25;
}
const frame = {
  t: 100, status: "running", lap: 12, lap_distance_m: 5000, lap_fraction: 0.37, sector: 2,
  in_pit: false, pit_phase: null, driver: "Kevin ESTRE", stint: 2, stint_lap: 3,
  tyre_age_laps: 14.2, tyre_compound: "SLICK", weather: {} as Frame["weather"], failure: null, channels,
} as Frame;

describe("CarPanel", () => {
  it("shows driver, energy, tyre wear and per-corner alarms", () => {
    render(<CarPanel frame={frame} focus={st("6", "HYPERCAR", { class_position: 3, interval: { seconds: 4.2 } })} specs={specs} />);
    expect(screen.getByText("Kevin ESTRE")).toBeTruthy();
    expect(screen.getByText("P3")).toBeTruthy();
    expect(screen.getByText("+4.2s")).toBeTruthy();
    expect(screen.getByTestId("energy-bar").textContent).toContain("42%");
    expect(screen.getByTestId("tyre-bar").querySelector(".bg-amber-500")).toBeTruthy(); // 15% < 20
    expect(screen.getByTestId("corner-tyre_pressure_rl_bar").dataset.level).toBe("alarm");
    expect(screen.getByTestId("corner-tyre_pressure_fl_bar").dataset.level).toBe("ok");
    expect(screen.getByTestId("car-status").textContent).toBe("RUNNING");
  });
});

const info = {
  duration_s: 86400,
  flag_periods: [
    { t: 0, flag: "GF", name: "GREEN" },
    { t: 24000, flag: "SF", name: "SAFETY_CAR" },
    { t: 29000, flag: "GF", name: "GREEN" },
    { t: 86000, flag: "FF", name: "CHEQUERED" },
  ],
} as unknown as SessionInfo;

describe("RaceTimeline", () => {
  it("renders periods, rain, pit stops and seeks on click", () => {
    const onSeek = vi.fn();
    const laps = [{ lap: 13, t_end: 2800, lap_time_s: 280, pit_time_s: 75 }] as LapSummary[];
    render(
      <RaceTimeline
        info={info}
        t={43200}
        laps={laps}
        weather={{ t: [0, 300, 600, 900], air_temp_c: [], track_temp_c: [], humidity_pct: [], rain_intensity: [0, 2, 3, 0] }}
        onSeek={onSeek}
      />,
    );
    expect(screen.getAllByTestId("tl-neutral")).toHaveLength(1);
    expect(screen.getAllByTestId("tl-rain")).toHaveLength(1); // two wet samples merged
    expect(screen.getAllByTestId("tl-pit")).toHaveLength(1);
    expect(screen.getByTestId("tl-cursor").style.left).toBe("50%");
    const bar = screen.getByTitle("Click to jump to this time");
    bar.getBoundingClientRect = () => ({ left: 0, width: 200 }) as DOMRect;
    fireEvent.click(bar, { clientX: 50 });
    expect(onSeek).toHaveBeenCalledWith(21600);
  });
});

describe("RaceTimeline - no future information", () => {
  it("hides safety cars that have not happened yet and clips the running one", () => {
    const { rerender } = render(<RaceTimeline info={info} t={10000} laps={[]} weather={null} />);
    expect(screen.queryAllByTestId("tl-neutral")).toHaveLength(0);
    rerender(<RaceTimeline info={info} t={25000} laps={[]} weather={null} />);
    const sc = screen.getAllByTestId("tl-neutral");
    expect(sc).toHaveLength(1);
    // started at 24000, shown only up to "now" (25000): width = 1000 / 86400
    expect(parseFloat(sc[0].style.width)).toBeCloseTo((1000 / 86400) * 100, 3);
  });
});

describe("TimingTower", () => {
  it("switches class", () => {
    const onChange = vi.fn();
    render(
      <TimingTower
        standings={[st("6", "HYPERCAR"), st("91", "LMGT3")]}
        focusCar="6"
        classFilter="HYPERCAR"
        onClassChange={onChange}
      />,
    );
    expect(screen.queryByTestId("row-91")).toBeNull();
    fireEvent.click(screen.getByText(/LMGT3/));
    expect(onChange).toHaveBeenCalledWith("LMGT3");
    fireEvent.click(screen.getByText("ALL"));
    expect(onChange).toHaveBeenCalledWith(null);
  });
});

describe("LapTrendChart", () => {
  it("plots the selected per-lap channel with threshold lines", () => {
    const laps = [1, 2, 3].map((lap) => ({ lap, channels: { coolant_pressure_bar: 2.2 - lap * 0.1, tyre_pressure_rl_bar: 1.9 } })) as unknown as LapSummary[];
    const byName = Object.fromEntries(specs.map((s) => [s.name, s]));
    render(<LapTrendChart laps={laps} specs={byName} />);
    const p = chartProps["chart-laptrend"];
    expect(p.data[0]).toEqual([1, 2, 3]);
    expect(p.data[1][2]).toBeCloseTo(1.9);
    expect(p.data[1].every((v) => v !== null && !Number.isNaN(v))).toBe(true);
    expect(p.data[2]).toEqual([1.6, 1.6, 1.6]); // warn line
    expect(p.data[3]).toEqual([1.2, 1.2, 1.2]); // alarm line
    fireEvent.change(screen.getByLabelText("Lap trend channel"), { target: { value: "tyre_pressure_rl_bar" } });
    expect(chartProps["chart-laptrend"].data[1]).toEqual([1.9, 1.9, 1.9]);
  });
});

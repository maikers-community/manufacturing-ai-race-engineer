import { describe, expect, it } from "vitest";
import { flagStyle, formatGap, formatLapTime, formatRaceTime, formatValue, thresholdLevel } from "./format";
import type { ChannelSpec } from "./types";

const coolant: ChannelSpec = {
  name: "coolant_temp_c",
  unit: "°C",
  group: "engine",
  label: "Coolant",
  warn_low: null,
  warn_high: 105,
  alarm_low: null,
  alarm_high: 115,
};
const pressure: ChannelSpec = { ...coolant, name: "p", unit: "bar", warn_high: null, alarm_high: null, warn_low: 1.6, alarm_low: 1.2 };

describe("formatRaceTime", () => {
  it("formats hours beyond 24 without wrapping", () => {
    expect(formatRaceTime(0)).toBe("00:00:00");
    expect(formatRaceTime(5 * 3600 + 15 * 60 + 9.9)).toBe("05:15:09");
    expect(formatRaceTime(24 * 3600 + 125)).toBe("24:02:05");
    expect(formatRaceTime(-5)).toBe("00:00:00");
  });
});

describe("formatLapTime", () => {
  it("formats lap times", () => {
    expect(formatLapTime(208.756)).toBe("3:28.756");
    expect(formatLapTime(45.1)).toBe("45.100");
    expect(formatLapTime(61.05)).toBe("1:01.050");
    expect(formatLapTime(null)).toBe("-");
  });
});

describe("formatGap", () => {
  it("handles seconds, laps and null", () => {
    expect(formatGap({ seconds: 27.461 })).toBe("+27.5s");
    expect(formatGap({ laps: 1 })).toBe("+1 lap");
    expect(formatGap({ laps: 3 })).toBe("+3 laps");
    expect(formatGap(null)).toBe("-");
  });
});

describe("thresholdLevel", () => {
  it("mirrors backend high thresholds", () => {
    expect(thresholdLevel(coolant, 95)).toBe("ok");
    expect(thresholdLevel(coolant, 105)).toBe("warn");
    expect(thresholdLevel(coolant, 116)).toBe("alarm");
  });
  it("mirrors backend low thresholds", () => {
    expect(thresholdLevel(pressure, 2.2)).toBe("ok");
    expect(thresholdLevel(pressure, 1.5)).toBe("warn");
    expect(thresholdLevel(pressure, 1.0)).toBe("alarm");
  });
  it("is ok without a spec", () => {
    expect(thresholdLevel(undefined, 1e9)).toBe("ok");
  });
});

describe("formatValue / flagStyle", () => {
  it("chooses sensible precision", () => {
    expect(formatValue(2.1234, "bar")).toBe("2.12");
    expect(formatValue(312.6, "km/h")).toBe("313");
    expect(formatValue(94.56, "°C")).toBe("94.6");
    expect(formatValue(NaN, "°C")).toBe("-");
  });
  it("maps flags", () => {
    expect(flagStyle("SF").label).toBe("SAFETY CAR");
    expect(flagStyle("GF").label).toBe("GREEN");
    expect(flagStyle("XYZ").label).toBe("XYZ");
  });
});

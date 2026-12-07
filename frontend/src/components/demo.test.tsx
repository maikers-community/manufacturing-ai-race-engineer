import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DemoGuide } from "./DemoGuide";

afterEach(cleanup);

describe("DemoGuide", () => {
  it("offers guided replay presets with their suggested speeds", () => {
    const onStart = vi.fn();
    render(<DemoGuide onStart={onStart} />);

    expect(screen.getByText(/Follow an early leak warning/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Start demo at 60×" }));
    expect(onStart).toHaveBeenCalledWith("lm24-cooling-leak-sc", 60);
    expect(screen.getAllByRole("button")).toHaveLength(3);
  });
});

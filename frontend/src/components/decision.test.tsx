import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DecisionPanel } from "./DecisionPanel";
import type { CombinedDecision } from "@/lib/types";

const decision = {
  t: 1200, as_of_t: 1200, strategy_as_of_t: 1200, key: "BOX_NOW|42|repair:cooling_leak",
  action: "BOX_NOW", box_lap: 42, repair: { kind: "repair", fault: "cooling_leak", component: "cooling", label: "replace hose", extra_s: 300, at: "this lap", lap: 42 },
  headline: "Box this lap and repair", reasons: ["Failure risk is rising"], chosen_option: "box_0", confidence: 0.8,
  driver: "technical", agrees_with_strategy: false, requires_approval: true,
  technical: { kind: "failure", status: "critical", fault: "cooling_leak", probability: 0.9 },
  strategy: { action: "STAY_OUT", option_id: "plan", headline: "Stay out", confidence: 0.7 },
  options: [{ id: "box_0", label: "Box this lap", box_lap: 42, stop_t: 1300, strategy_delta_s: -10, strategy_p10_s: -20, strategy_p90_s: 0, p_better: 0.4, repair_s: 300, p_fail_before_stop: 0.01, risk_s: 100, expected_s: -410 }],
  assumptions: ["Repair costs are estimates"], advisory: "Proposal only.", health_available: true, approval: null,
} as CombinedDecision;

afterEach(cleanup);

describe("DecisionPanel", () => {
  it("shows the recommended call, expected cost, assumptions, and submits either verdict", () => {
    const onVerdict = vi.fn();
    render(<DecisionPanel decision={decision} onVerdict={onVerdict} />);
    expect(screen.getByTestId("decision-action").textContent).toContain("BOX THIS LAP");
    expect(screen.getByTestId("decision-options").textContent).toContain("−410s");
    expect(screen.getByTestId("decision-assumptions").textContent).toContain("Repair costs are estimates");
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    fireEvent.click(screen.getByRole("button", { name: "Reject" }));
    expect(onVerdict.mock.calls).toEqual([["approved"], ["rejected"]]);
  });

  it("shows the recorded verdict and disables controls while saving", () => {
    render(<DecisionPanel decision={{ ...decision, approval: { id: 1, t: 1200, key: decision.key, verdict: "approved", note: "go", action: "BOX_NOW", box_lap: 42, repair: decision.repair, headline: decision.headline, driver: "technical", agrees_with_strategy: false, recorded_at_unix: 1 } }} busy onVerdict={() => {}} />);
    expect(screen.getByTestId("decision-verdict").textContent).toContain("approved");
    expect((screen.getByRole("button", { name: "Approve" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("renders the empty loading state", () => {
    render(<DecisionPanel decision={null} onVerdict={() => {}} />);
    expect(screen.getByText(/decision loading/)).toBeTruthy();
  });
});

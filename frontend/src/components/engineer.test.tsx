import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const { agentStatus, askEngineer, rateEngineerAnswer } = vi.hoisted(() => ({
  agentStatus: vi.fn(),
  askEngineer: vi.fn(),
  rateEngineerAnswer: vi.fn(),
}));
vi.mock("@/lib/api", () => ({ api: { agentStatus, askEngineer, rateEngineerAnswer } }));

import { EngineerPanel } from "./EngineerPanel";

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("EngineerPanel", () => {
  it("shows setup guidance when the server has no OpenAI key", async () => {
    agentStatus.mockResolvedValue({ enabled: false, model: "gpt-test" });
    render(<EngineerPanel t={125} />);
    expect((await screen.findByTestId("engineer-unavailable")).innerHTML).toContain("backend/.env");
    expect((screen.getByRole("textbox", { name: /Ask Apex/ }) as HTMLInputElement).disabled).toBe(true);
  });

  it("submits the current replay time, conversation, and renders cited results", async () => {
    agentStatus.mockResolvedValue({ enabled: true, model: "gpt-test" });
    askEngineer
      .mockResolvedValueOnce({ answer: "Car #6 is P2.", feedback_id: "answer-1", as_of_seconds: 125, model: "gpt-test", tools_used: ["get_race_state"], sources: [{ id: "live:race_state", label: "2024 Le Mans" }] })
      .mockResolvedValueOnce({ answer: "The 2023 SC pit loss was about 60s.", feedback_id: "answer-2", as_of_seconds: 130, model: "gpt-test", tools_used: ["search_race_history"], sources: [{ id: "2023-pit-prior-SC", label: "2023 Le Mans" }] });
    const { rerender } = render(<EngineerPanel t={125} />);
    const input = await screen.findByRole("textbox", { name: /Ask Apex/ });
    fireEvent.change(input, { target: { value: "How is the car?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Car #6 is P2.")).toBeTruthy();
    expect(screen.getByTestId("engineer-welcome").textContent).toContain("I’m Apex, your race engineer.");
    expect(screen.getByRole("button", { name: "Should we pit now? Explain the risks." })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Mark answer helpful" }));
    expect(rateEngineerAnswer).toHaveBeenCalledWith({ feedback_id: "answer-1", rating: "helpful" });
    expect(await screen.findByRole("status")).toBeTruthy();
    expect(askEngineer).toHaveBeenNthCalledWith(1, { message: "How is the car?", t: 125, history: [] });
    expect(screen.getByTestId("engineer-messages").textContent).toContain("live:race_state");
    expect(screen.getByRole("button", { name: "Should we pit now? Explain the risks." })).toBeTruthy();

    rerender(<EngineerPanel t={130} />);
    fireEvent.change(screen.getByRole("textbox", { name: /Ask Apex/ }), { target: { value: "How about safety cars?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    await screen.findByText("The 2023 SC pit loss was about 60s.");
    await waitFor(() => expect(askEngineer).toHaveBeenCalledTimes(2));
    expect(askEngineer.mock.calls[1][0].history).toEqual([
      { role: "user", content: "How is the car?" },
      { role: "model", content: "Car #6 is P2." },
    ]);
  });
});

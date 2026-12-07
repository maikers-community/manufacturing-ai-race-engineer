"""What a technical problem costs: repair time and the cost of the failure itself.

These are engineering estimates, not measurements: teams do not publish garage repair times
per component, and the faults are synthetic (Phase 1). They are kept in one table so they
are easy to audit and change, and every decision lists the ones it used.
"""

from __future__ import annotations

from dataclasses import dataclass

DNF = "dnf"
# A retirement throws away the whole race result. In seconds that is the full scheduled race:
# no realistic repair or extra stop costs anything close to it, so the engine always repairs a
# fault that would otherwise end the race, and the question becomes *when*.
DNF_COST_S = 24 * 3600.0
INSPECT_S = 60.0  # look at an unexplained anomaly during a planned stop
SENSOR_CHECK_S = 0.0  # swap/recalibrate a suspect sensor during a planned stop


@dataclass(frozen=True)
class FaultCost:
    fault: str
    repair: str  # what the crew does
    repair_s: float  # extra time in the pits/garage on top of a normal stop
    failure: str  # DNF, or "time" (the car survives the failure but loses time)
    failure_cost_s: float  # used when failure == "time"

    def cost_of_failure_s(self) -> float:
        return DNF_COST_S if self.failure == DNF else self.failure_cost_s


FAULT_COSTS: dict[str, FaultCost] = {
    c.fault: c
    for c in [
        FaultCost("cooling_leak", "replace the leaking hose and refill coolant", 300.0, DNF, 0.0),
        FaultCost("gearbox_bearing", "change the gearbox", 1500.0, DNF, 0.0),
        FaultCost("brake_disc_fr", "change the front-right disc and pads", 360.0, DNF, 0.0),
        # tyres are changed in a normal stop anyway; a deflation means a slow lap back on a
        # flat tyre plus the risk of floor damage
        FaultCost("slow_puncture_rl", "change tyres (part of a normal stop)", 0.0, "time", 400.0),
        # the hybrid shuts down for safety: back to the garage to reset and cool it down
        FaultCost(
            "hybrid_battery_overheat",
            "clear the battery cooling duct and reset the hybrid system",
            180.0,
            "time",
            900.0,
        ),
    ]
}


def assumptions_text() -> list[str]:
    out = [
        "Repair times and failure costs are engineering estimates (not published by teams); "
        "the faults themselves are simulated.",
        f"A retirement (DNF) is valued as losing the whole race ({DNF_COST_S / 3600:.0f} h): "
        "a fault that ends the race is always repaired, the question is when.",
    ]
    for c in FAULT_COSTS.values():
        fail = "retirement" if c.failure == DNF else f"~{c.failure_cost_s:.0f}s lost"
        out.append(f"{c.fault}: {c.repair} (+{c.repair_s:.0f}s); if it fails: {fail}.")
    out.append(
        f"Unexplained anomaly: inspect at the planned stop (+{INSPECT_S:.0f}s). "
        "Suspected sensor fault: no extra stop, check the sensor at the planned stop."
    )
    out.append(
        "The predicted failure range from predictive maintenance is treated as a 90% interval "
        "(two half-normals around the predicted time), which errs on the side of stopping early."
    )
    return out

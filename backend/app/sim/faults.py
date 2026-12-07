"""Fault injection: developing mechanical problems with a hidden ground truth.

Every fault progresses from onset to failure. Severity follows a slow-then-fast curve
(p ** shape), so early on the change is buried in sensor noise and only becomes obvious
near the end - exactly the "detect before the threshold" problem from the brief. Most
faults move *several* correlated channels, while `sensor_drift_*` moves one channel only
(a false-alarm case the predictive model must learn to discount).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FaultType:
    id: str
    component: str
    description: str
    effects: dict[str, float]  # channel -> delta at full severity
    load_sensitive: tuple[str, ...] = ()  # channels whose delta scales with engine load
    causes_failure: bool = True
    failure_mode: str = ""
    shape: float = 2.2  # severity = progress ** shape
    wear_multiplier: dict[str, float] = field(default_factory=dict)  # extra wear at full severity


FAULT_TYPES: dict[str, FaultType] = {
    f.id: f
    for f in [
        FaultType(
            id="cooling_leak",
            component="cooling_system",
            description="Slow coolant leak: coolant pressure decays, temperatures creep up, "
            "pump cavitation raises pump vibration.",
            effects={
                "coolant_temp_c": 30.0,
                "coolant_pressure_bar": -1.1,
                "coolant_pump_vibration_g": 0.9,
                "engine_oil_temp_c": 9.0,
            },
            load_sensitive=("coolant_temp_c", "engine_oil_temp_c"),
            failure_mode="Engine overheat - car stops on track",
        ),
        FaultType(
            id="gearbox_bearing",
            component="gearbox",
            description="Gearbox bearing wear: rising oil temperature and vibration.",
            effects={"gearbox_oil_temp_c": 22.0, "gearbox_vibration_g": 1.6},
            load_sensitive=("gearbox_oil_temp_c",),
            failure_mode="Gearbox seizure",
            shape=2.6,
        ),
        FaultType(
            id="brake_disc_fr",
            component="brakes_front_right",
            description="Front-right brake disc/pad degradation: hotter brake, faster wear, "
            "judder under braking.",
            effects={"brake_temp_fr_c": 230.0, "vibration_chassis_g": 0.35},
            wear_multiplier={"brake_pad_fr_mm": 3.0},
            failure_mode="Front-right brake failure",
        ),
        FaultType(
            id="slow_puncture_rl",
            component="tyre_rear_left",
            description="Slow puncture rear-left: pressure loss, carcass heating, vibration.",
            effects={
                "tyre_pressure_rl_bar": -0.95,
                "tyre_temp_rl_c": 16.0,
                "vibration_chassis_g": 0.4,
            },
            failure_mode="Rear-left tyre deflation",
            shape=1.8,
        ),
        FaultType(
            id="hybrid_battery_overheat",
            component="hybrid_system",
            description="ERS battery cooling degradation: battery temperature rises, the "
            "system derates deployment.",
            effects={"ers_battery_temp_c": 26.0, "ers_deploy_kw": -120.0},
            load_sensitive=("ers_battery_temp_c",),
            failure_mode="Hybrid system shutdown (safety)",
        ),
        FaultType(
            id="sensor_drift_coolant",
            component="coolant_temp_sensor",
            description="Coolant temperature sensor drift - single channel, no physical "
            "problem (false alarm case).",
            effects={"coolant_temp_c": 16.0},
            causes_failure=False,
            shape=1.0,
        ),
    ]
}


@dataclass(frozen=True)
class FaultInstance:
    type: str
    onset_s: float
    time_to_failure_s: float  # from onset to failure (or to full drift for sensor faults)
    label: str = ""

    def __post_init__(self) -> None:
        if self.type not in FAULT_TYPES:
            raise ValueError(f"Unknown fault type '{self.type}'. Known: {sorted(FAULT_TYPES)}")
        if self.time_to_failure_s <= 0:
            raise ValueError("time_to_failure_s must be > 0")

    @property
    def spec(self) -> FaultType:
        return FAULT_TYPES[self.type]

    @property
    def failure_time_s(self) -> float | None:
        return self.onset_s + self.time_to_failure_s if self.spec.causes_failure else None

    def progress(self, t: float) -> float:
        if t <= self.onset_s:
            return 0.0
        return min((t - self.onset_s) / self.time_to_failure_s, 1.0)

    def severity(self, t: float) -> float:
        return self.progress(t) ** self.spec.shape

    def effect(self, t: float, load: float) -> dict[str, float]:
        """Channel deltas at time t. `load` in 0..1 (smoothed throttle)."""
        s = self.severity(t)
        if s <= 0:
            return {}
        out = {}
        for ch, amp in self.spec.effects.items():
            k = (0.6 + 0.4 * load) if ch in self.spec.load_sensitive else 1.0
            out[ch] = amp * s * k
        return out

    def truth(self, t: float) -> dict:
        p = self.progress(t)
        fail_t = self.failure_time_s
        return {
            "type": self.type,
            "label": self.label or self.spec.description,
            "component": self.spec.component,
            "active": p > 0,
            "progress": round(p, 4),
            "severity": round(self.severity(t), 4),
            "causes_failure": self.spec.causes_failure,
            "failure_time_s": fail_t,
            "time_to_failure_s": None if fail_t is None else round(max(fail_t - t, 0.0), 1),
            "failed": fail_t is not None and t >= fail_t,
        }


def combine_effects(faults: list[FaultInstance], t: float, load: float) -> dict[str, float]:
    total: dict[str, float] = {}
    for f in faults:
        for ch, d in f.effect(t, load).items():
            total[ch] = total.get(ch, 0.0) + d
    return total

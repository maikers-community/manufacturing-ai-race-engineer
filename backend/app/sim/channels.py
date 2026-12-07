"""Sensor channel catalogue: units, grouping and the *conventional* alarm limits.

The limits represent what a classic threshold-based monitoring system would use. Phase 3's
predictive models aim to flag problems well before these limits are crossed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    unit: str
    group: str
    label: str
    warn_low: float | None = None
    warn_high: float | None = None
    alarm_low: float | None = None
    alarm_high: float | None = None


CHANNEL_SPECS: list[ChannelSpec] = [
    # driving
    ChannelSpec("speed_kph", "km/h", "driving", "Speed"),
    ChannelSpec("rpm", "rpm", "driving", "Engine speed", warn_high=9300),
    ChannelSpec("gear", "", "driving", "Gear"),
    ChannelSpec("throttle_pct", "%", "driving", "Throttle"),
    ChannelSpec("brake_pct", "%", "driving", "Brake pressure"),
    # engine / cooling
    ChannelSpec(
        "coolant_temp_c", "°C", "engine", "Coolant temperature", warn_high=105, alarm_high=115
    ),
    ChannelSpec(
        "coolant_pressure_bar", "bar", "engine", "Coolant pressure", warn_low=1.6, alarm_low=1.2
    ),
    ChannelSpec(
        "coolant_pump_vibration_g",
        "g",
        "engine",
        "Coolant pump vibration",
        warn_high=1.1,
        alarm_high=1.5,
    ),
    ChannelSpec(
        "engine_oil_temp_c", "°C", "engine", "Engine oil temperature", warn_high=128, alarm_high=135
    ),
    ChannelSpec(
        "engine_oil_pressure_bar",
        "bar",
        "engine",
        "Engine oil pressure",
        warn_low=1.5,
        alarm_low=1.0,
    ),
    ChannelSpec("fuel_flow_kgh", "kg/h", "engine", "Fuel flow"),
    # gearbox / chassis
    ChannelSpec(
        "gearbox_oil_temp_c",
        "°C",
        "gearbox",
        "Gearbox oil temperature",
        warn_high=120,
        alarm_high=130,
    ),
    ChannelSpec(
        "gearbox_vibration_g", "g", "gearbox", "Gearbox vibration", warn_high=1.6, alarm_high=2.2
    ),
    ChannelSpec(
        "vibration_chassis_g", "g", "chassis", "Chassis vibration", warn_high=1.8, alarm_high=2.4
    ),
    # hybrid
    ChannelSpec(
        "ers_battery_temp_c", "°C", "hybrid", "ERS battery temperature", warn_high=60, alarm_high=65
    ),
    ChannelSpec("ers_soc_pct", "%", "hybrid", "ERS state of charge"),
    ChannelSpec("ers_deploy_kw", "kW", "hybrid", "ERS deployment"),
    # brakes
    *[
        ChannelSpec(
            f"brake_temp_{w}_c",
            "°C",
            "brakes",
            f"Brake temperature {w.upper()}",
            warn_high=900 if w[0] == "f" else 750,
            alarm_high=1000 if w[0] == "f" else 850,
        )
        for w in ("fl", "fr", "rl", "rr")
    ],
    *[
        ChannelSpec(
            f"brake_pad_{w}_mm", "mm", "brakes", f"Brake pad {w.upper()}", warn_low=8, alarm_low=5
        )
        for w in ("fl", "fr", "rl", "rr")
    ],
    # tyres
    *[
        ChannelSpec(
            f"tyre_temp_{w}_c",
            "°C",
            "tyres",
            f"Tyre temperature {w.upper()}",
            warn_high=115,
            alarm_high=125,
        )
        for w in ("fl", "fr", "rl", "rr")
    ],
    *[
        ChannelSpec(
            f"tyre_pressure_{w}_bar",
            "bar",
            "tyres",
            f"Tyre pressure {w.upper()}",
            warn_low=1.6,
            alarm_low=1.3,
            warn_high=2.3,
        )
        for w in ("fl", "fr", "rl", "rr")
    ],
    ChannelSpec("tyre_wear_pct", "%", "tyres", "Tyre tread remaining (est.)", warn_low=20),
    # energy
    ChannelSpec(
        "virtual_energy_pct", "%", "energy", "Virtual energy tank", warn_low=8, alarm_low=3
    ),
    # environment
    ChannelSpec("air_temp_c", "°C", "environment", "Air temperature"),
    ChannelSpec("track_temp_c", "°C", "environment", "Track temperature"),
]

CHANNEL_NAMES = [c.name for c in CHANNEL_SPECS]
CHANNELS_BY_NAME = {c.name: c for c in CHANNEL_SPECS}


def channel_catalog() -> list[dict]:
    return [asdict(c) for c in CHANNEL_SPECS]


def threshold_status(name: str, value: float) -> str:
    """Classic threshold check: 'ok' | 'warn' | 'alarm'."""
    spec = CHANNELS_BY_NAME.get(name)
    if spec is None:
        return "ok"
    if (spec.alarm_high is not None and value >= spec.alarm_high) or (
        spec.alarm_low is not None and value <= spec.alarm_low
    ):
        return "alarm"
    if (spec.warn_high is not None and value >= spec.warn_high) or (
        spec.warn_low is not None and value <= spec.warn_low
    ):
        return "warn"
    return "ok"

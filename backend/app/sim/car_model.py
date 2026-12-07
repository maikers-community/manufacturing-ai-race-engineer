"""Telemetry model for the focus car.

The car's *movement* comes from real timing data: every lap/sector time, pit stop, driver
change, safety-car lap and rain period of the chosen car. On top of that we synthesise
the on-board sensor channels (teams never publish these) with simple physical relations:
thermal load follows pace, brakes heat in braking zones and cool on straights, tyres wear
with stint age and track temperature, energy drains with distance and refills at stops.

``frame_at(t)`` is a pure function of t (noise is seeded by time), so the simulation can
be replayed, paused and seeked deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.sim.channels import CHANNEL_NAMES
from app.sim.faults import FaultInstance, combine_effects
from app.sim.track import TrackProfile, gear_for_speed, rpm_for
from app.sim.weather import WeatherModel

TYRE_CHANGE_PIT_S = 82.0  # pit lane time above which we assume tyres were changed
TYRE_MAX_AGE_LAPS = 22.0  # ...or when the set has done roughly a double stint
MAX_SPEED_KPH = 342.0
MAX_PACE_SCALE = 1.08
PIT_TRANSIT_S = 14.0  # pit-lane driving time each side of the stationary stop
BRAKE_PAD_NEW_MM = 32.0
BRAKE_PAD_CHANGE_BELOW_MM = 12.0
NOISE_TICK_S = 0.1
MAX_STINT_SCALE = 1.1  # energy per lap at most 10% above the car's typical stint


@dataclass
class LapState:
    idx: int
    lap: int
    start: float
    end: float
    lap_time: float
    pit_time: float
    in_pit_at_line: bool
    sector_times: tuple[float, float, float] | None
    pace: float  # 1.0 == reference green-flag pace
    thermal_ema: float
    stint: int
    stint_lap: int
    tyre_age_laps: float
    tyre_compound: str
    tyres_changed: bool
    energy_start: float
    energy_used: float
    pad_start: dict[str, float]
    pad_wear: dict[str, float]
    driver: str
    driver_number: int
    flag: str


class CarModel:
    def __init__(
        self,
        car_laps: pd.DataFrame,
        track: TrackProfile,
        weather: WeatherModel,
        faults: list[FaultInstance] | None = None,
        seed: int = 7,
    ):
        if car_laps.empty:
            raise ValueError("Focus car has no laps")
        self.laps_df = car_laps.sort_values("lap").reset_index(drop=True)
        self.track = track
        self.weather = weather
        self.faults = faults or []
        self.seed = seed
        self.tmpl_sectors = track.sector_ref_times()
        self.ref_sectors = self._car_reference_sectors()
        self._heat = self._brake_heat_profile()
        self.lap_states = self._precompute()
        self._ends = np.array([s.end for s in self.lap_states])
        failures = [f.failure_time_s for f in self.faults if f.failure_time_s is not None]
        self.failure_time = min(failures) if failures else None
        self.failure_fault = (
            min(
                (f for f in self.faults if f.failure_time_s is not None),
                key=lambda f: f.failure_time_s,
            )
            if failures
            else None
        )

    # ------------------------------------------------------------ precompute
    def _car_reference_sectors(self) -> tuple[float, float, float]:
        """Median green-flag, no-pit sector times of this car = '100% pace'."""
        df = self.laps_df
        green = df[(df["flag"] == "GF") & (df["pit_time_s"] == 0) & (~df["in_pit_at_line"])]
        secs = green[["s1_s", "s2_s", "s3_s"]].dropna()
        if len(secs) < 5:
            return self.tmpl_sectors
        return tuple(float(x) for x in secs.median().to_numpy())

    def _brake_heat_profile(self, decay_m: float = 650.0) -> np.ndarray:
        d = self.track.dist
        L = self.track.length_m
        heat = np.zeros_like(d)
        for zd, peak in self.track.braking_zones:
            delta = (d - zd) % L
            heat += peak * np.exp(-delta / decay_m)
        return heat / max(heat.max(), 1e-9)

    def _wear_multiplier(self, channel: str, t: float) -> float:
        m = 1.0
        for f in self.faults:
            extra = f.spec.wear_multiplier.get(channel)
            if extra:
                m += (extra - 1.0) * f.severity(t)
        return m

    def _precompute(self) -> list[LapState]:
        rng = np.random.default_rng([self.seed, 99])
        ref_lap = sum(self.ref_sectors)
        df = self.laps_df
        n = len(df)

        pit = df["pit_time_s"].to_numpy(float)
        lap_time = df["lap_time_s"].to_numpy(float)
        on_track = np.maximum(lap_time - pit, 1.0)
        pace = np.clip(ref_lap / on_track, 0.2, 1.05)

        # stint boundaries: a stint starts on the first lap and on every lap with a pit stop
        stint_id = np.cumsum(pit > 0)

        # energy: consumption ~ pace^2 per lap, normalised so each stint ends at a small reserve
        cons = pace**2 * (on_track / np.maximum(lap_time, 1.0))
        energy_start = np.zeros(n)
        energy_used = np.zeros(n)
        stints = [np.flatnonzero(stint_id == s) for s in np.unique(stint_id)]
        scales: list[float | None] = []
        for idx in stints:
            if idx[-1] == n - 1:  # final stint: not necessarily run to empty
                scales.append(None)
                continue
            reserve = rng.uniform(2.0, 5.0)
            scales.append((100.0 - reserve) / max(cons[idx].sum(), 1e-9))
        known = [s for s in scales if s is not None]
        typical = float(np.median(known)) if known else 100.0 / 12.0
        for idx, scale in zip(stints, scales, strict=True):
            # a short stint (splash, early stop) ends with energy left, it does not burn the
            # whole tank in a few laps: never consume faster than a typical stint
            scale = typical if scale is None else min(scale, typical * MAX_STINT_SCALE)
            cum = 100.0
            for i in idx:
                energy_start[i] = cum
                energy_used[i] = cons[i] * scale
                cum = max(cum - energy_used[i], 0.0)

        states: list[LapState] = []
        ema = 0.9
        tyre_age = 0.0
        compound = "SLICK"
        stint_lap = 0
        pads = {w: BRAKE_PAD_NEW_MM for w in ("fl", "fr", "rl", "rr")}
        base_wear = {"fl": 0.060, "fr": 0.066, "rl": 0.040, "rr": 0.043}  # mm per green lap

        for i in range(n):
            row = df.iloc[i]
            tyres_changed = False
            if pit[i] > 0:
                stint_lap = 0
                if pit[i] >= TYRE_CHANGE_PIT_S or tyre_age >= TYRE_MAX_AGE_LAPS:
                    tyres_changed = True
                    tyre_age = 0.0
                    wet = self.weather.wet_fraction(row["start_s"] - 600, row["start_s"])
                    compound = "WET" if wet >= 0.5 else "SLICK"
                if (
                    min(pads["fl"], pads["fr"]) < BRAKE_PAD_CHANGE_BELOW_MM
                    and pit[i] >= TYRE_CHANGE_PIT_S
                ):
                    pads = {w: BRAKE_PAD_NEW_MM for w in pads}
            elif i == 0:
                wet = self.weather.wet_fraction(-600, 0)
                compound = "WET" if wet >= 0.5 else "SLICK"
            ema = 0.55 * ema + 0.45 * pace[i]
            sectors = (row["s1_s"], row["s2_s"], row["s3_s"])
            sec_ok = all(np.isfinite(sectors)) and all(x > 0 for x in sectors)
            wear = {}
            for w, base in base_wear.items():
                mult = self._wear_multiplier(f"brake_pad_{w}_mm", float(row["start_s"]))
                wear[w] = base * pace[i] ** 2 * mult
            states.append(
                LapState(
                    idx=i,
                    lap=int(row["lap"]),
                    start=float(row["start_s"]),
                    end=float(row["elapsed_s"]),
                    lap_time=float(lap_time[i]),
                    pit_time=float(pit[i]),
                    in_pit_at_line=bool(row["in_pit_at_line"]),
                    sector_times=tuple(float(x) for x in sectors) if sec_ok else None,
                    pace=float(pace[i]),
                    thermal_ema=float(ema),
                    stint=int(stint_id[i]) + 1,
                    stint_lap=stint_lap,
                    tyre_age_laps=tyre_age,
                    tyre_compound=compound,
                    tyres_changed=tyres_changed,
                    energy_start=float(energy_start[i]),
                    energy_used=float(energy_used[i]),
                    pad_start=dict(pads),
                    pad_wear=wear,
                    driver=str(row["driver_name"]),
                    driver_number=int(row["driver_number"]),
                    flag=str(row["flag"]),
                )
            )
            # tyre wear "age" accrues faster at high pace, slower behind the safety car
            tyre_age += pace[i] ** 2
            stint_lap += 1
            pads = {w: pads[w] - wear[w] for w in pads}
        return states

    # --------------------------------------------------------------- queries
    @property
    def start_time(self) -> float:
        return self.lap_states[0].start

    @property
    def end_time(self) -> float:
        return float(self._ends[-1])

    def lap_state_at(self, t: float) -> LapState | None:
        i = int(np.searchsorted(self._ends, t, side="right"))
        if i >= len(self.lap_states):
            return None
        return self.lap_states[i]

    def _position_in_lap(self, ls: LapState, since: float) -> dict:
        """Where is the car within lap `ls`, `since` seconds after the lap started?"""
        tr = self.track
        if ls.pit_time > 0 and since < ls.pit_time:
            transit = min(PIT_TRANSIT_S, ls.pit_time / 3)
            if since < transit:
                phase, speed = "pit_entry", tr.pit_speed_limit_kph
            elif since > ls.pit_time - transit:
                phase, speed = "pit_exit", tr.pit_speed_limit_kph
            else:
                phase, speed = "pit_stationary", 0.0
            return {
                "in_pit": True,
                "pit_phase": phase,
                "dist": 0.0,
                "speed": speed,
                "scale": 0.0,
                "fraction": 0.0,
            }

        tau = since - ls.pit_time
        on_track = max(ls.lap_time - ls.pit_time, 1.0)
        R = self.tmpl_sectors  # template time units (for placing the car on the profile)
        C = self.ref_sectors  # this car's real 100%-pace sector times
        if ls.sector_times is not None:
            s1, s2, s3 = ls.sector_times
            s1 = s1 - ls.pit_time
            if s1 <= C[0] * 0.5:  # pit time not (fully) inside S1 -> fall back to uniform
                secs = tuple(on_track * c / sum(C) for c in C)
            else:
                secs = (s1, s2, s3)
        else:
            secs = tuple(on_track * c / sum(C) for c in C)

        cum_real = np.cumsum((0.0,) + tuple(secs))
        cum_ref = np.cumsum((0.0,) + tuple(R))
        k = int(np.clip(np.searchsorted(cum_real, tau, side="right") - 1, 0, 2))
        frac_in = np.clip((tau - cum_real[k]) / max(secs[k], 1e-6), 0.0, 1.0)
        ref_t = cum_ref[k] + frac_in * R[k]
        dist = tr.dist_at_ref_time(ref_t)
        # pace relative to this car's normal green-flag pace (1.0 = flat out)
        scale = float(np.clip(C[k] / max(secs[k], 1e-6), 0.0, MAX_PACE_SCALE))
        # the template is calibrated to the car's pace, then slowed/sped up for this lap
        speed = tr.sample(dist)["speed_kph"] * (R[k] / C[k]) * scale
        speed = min(speed, MAX_SPEED_KPH)
        if ls.in_pit_at_line and ls.end - (ls.start + since) < PIT_TRANSIT_S:
            speed = min(speed, tr.pit_speed_limit_kph)
        return {
            "in_pit": False,
            "pit_phase": None,
            "dist": dist,
            "speed": speed,
            "scale": float(scale),
            "fraction": dist / tr.length_m,
        }

    def frame_at(self, t: float) -> dict:
        """Full telemetry frame at race time t (seconds since the start)."""
        noise = np.random.default_rng([self.seed, int(round(max(t, 0) / NOISE_TICK_S))])
        z = noise.standard_normal(48)
        zi = iter(z)

        def n(sigma: float) -> float:
            return float(next(zi)) * sigma

        status = "running"
        t_phys = t
        failed_fault = None
        if self.failure_time is not None and t >= self.failure_time:
            status = "failed"
            failed_fault = self.failure_fault
            t_phys = self.failure_time

        ls = self.lap_state_at(t_phys)
        if ls is None:
            ls = self.lap_states[-1]
            since = ls.lap_time
            status = "finished" if ls.flag == "FF" else "retired"
            pos = {
                "in_pit": False,
                "pit_phase": None,
                "dist": 0.0,
                "speed": 0.0,
                "scale": 0.0,
                "fraction": 0.0,
            }
        else:
            since = t_phys - ls.start
            pos = self._position_in_lap(ls, since)
        if status != "running":
            pos = dict(pos, speed=0.0)
        if pos["in_pit"] and status == "running":
            status = "pit"

        wx = self.weather.at(t)
        air, track_t = wx["air_temp_c"], wx["track_temp_c"]
        wet = 1.0 if wx["raining"] else 0.0
        smp = self.track.sample(pos["dist"])
        scale = pos["scale"]
        moving = pos["speed"] > 1.0
        speed = max(pos["speed"] + (n(0.6) if moving else 0.0), 0.0)

        throttle = (
            smp["throttle"] * min(1.0, scale**1.5)
            if moving and not pos["in_pit"]
            else (0.15 if moving else 0.0)
        )
        brake = smp["brake"] * min(1.0, scale**2) if moving and not pos["in_pit"] else 0.0
        gear = gear_for_speed(speed) if moving else (1 if status == "pit" else 0)
        rpm = rpm_for(speed, gear) if moving else (1800.0 if status in ("pit",) else 0.0)
        if moving:
            rpm += n(40)
        load_inst = smp["throttle_smooth"] * min(scale, 1.05) if moving else 0.05
        ema = ls.thermal_ema
        frac_lap = float(np.clip(since / max(ls.lap_time, 1e-6), 0.0, 1.0))

        effects = combine_effects(self.faults, t_phys, load_inst)

        def fx(ch: str) -> float:
            return effects.get(ch, 0.0)

        ch: dict[str, float] = {}
        ch["speed_kph"] = speed
        ch["rpm"] = max(rpm, 0.0)
        ch["gear"] = float(gear)
        ch["throttle_pct"] = float(np.clip(throttle * 100 + (n(1.0) if moving else 0), 0, 100))
        ch["brake_pct"] = float(np.clip(brake * 100, 0, 100))

        coolant_base = 82 + 0.25 * (air - 20) + 10 * ema + 4 * load_inst
        ch["coolant_temp_c"] = coolant_base + fx("coolant_temp_c") + n(0.35)
        ch["coolant_pressure_bar"] = (
            2.1 + 0.02 * (coolant_base - 85) + fx("coolant_pressure_bar") + n(0.02)
        )
        ch["coolant_pump_vibration_g"] = max(
            0.35 + 0.25 * ch["rpm"] / 9000 + fx("coolant_pump_vibration_g") + n(0.03), 0.0
        )
        oil_t = 98 + 0.2 * (air - 20) + 12 * ema + 3 * load_inst + fx("engine_oil_temp_c")
        ch["engine_oil_temp_c"] = oil_t + n(0.3)
        ch["engine_oil_pressure_bar"] = max(
            (1.2 + 4.0 * ch["rpm"] / 9000 - 0.01 * (oil_t - 110) + n(0.05))
            if ch["rpm"] > 0
            else 0.0,
            0.0,
        )
        ch["fuel_flow_kgh"] = max(
            95 * throttle * min(scale, 1.0) + (6 if ch["rpm"] > 0 else 0) + n(1.0), 0
        )

        ch["gearbox_oil_temp_c"] = (
            88 + 0.2 * (air - 20) + 10 * ema + fx("gearbox_oil_temp_c") + n(0.3)
        )
        gb_fault = fx("gearbox_vibration_g")
        ch["gearbox_vibration_g"] = max(
            0.4 + 0.5 * speed / 340 + n(0.04) + gb_fault * (1 + 0.35 * n(1.0)), 0.0
        )
        ch["vibration_chassis_g"] = max(
            0.6 + 0.8 * speed / 340 + 0.15 * wet + fx("vibration_chassis_g") + n(0.06), 0.0
        )

        ch["ers_battery_temp_c"] = (
            38 + 0.3 * (air - 20) + 10 * ema + fx("ers_battery_temp_c") + n(0.25)
        )
        ch["ers_soc_pct"] = float(
            np.clip(55 + 22 * np.sin(2 * np.pi * pos["fraction"]) + n(0.8), 0, 100)
        )
        deploy = 200.0 if (throttle > 0.9 and speed > 190) else 0.0
        ch["ers_deploy_kw"] = max(deploy + (fx("ers_deploy_kw") if deploy else 0.0), 0.0)

        heat = float(np.interp(pos["dist"], self.track.dist, self._heat)) if moving else 0.0
        p2 = min(scale, 1.05) ** 2
        front = track_t + 150 + 650 * heat * p2 - 40 * wet
        rear = track_t + 120 + 430 * heat * p2 - 30 * wet
        if not moving:
            front = rear = track_t + 120
        for w, base, off in (
            ("fl", front, -8),
            ("fr", front, 12),
            ("rl", rear, -5),
            ("rr", rear, 6),
        ):
            ch[f"brake_temp_{w}_c"] = base + off + fx(f"brake_temp_{w}_c") + n(4.0)
            ch[f"brake_pad_{w}_mm"] = ls.pad_start[w] - ls.pad_wear[w] * frac_lap

        age = ls.tyre_age_laps + frac_lap * ls.pace**2
        tyre_base = 0.55 * track_t + 55 + 20 * load_inst + 0.35 * age - 25 * wet
        if ls.tyre_compound == "WET":
            tyre_base += 12 * wet - 8 * (1 - wet)
        if not moving:
            tyre_base = 0.55 * track_t + 45
        for w, off in (("fl", 4.0), ("fr", 1.0), ("rl", 2.0), ("rr", 0.0)):
            temp = tyre_base + off + fx(f"tyre_temp_{w}_c") + n(0.6)
            ch[f"tyre_temp_{w}_c"] = temp
            ch[f"tyre_pressure_{w}_bar"] = (
                1.55 + (temp - 20) * 0.0055 + fx(f"tyre_pressure_{w}_bar") + n(0.008)
            )
        wear_rate = 2.7 * (1 + 0.012 * (track_t - 30)) * (0.7 if ls.tyre_compound == "WET" else 1.0)
        ch["tyre_wear_pct"] = float(np.clip(100 - wear_rate * age, 0, 100))

        ch["virtual_energy_pct"] = float(
            np.clip(ls.energy_start - ls.energy_used * frac_lap, 0, 100)
        )
        ch["air_temp_c"] = air
        ch["track_temp_c"] = track_t

        channels = {k: round(float(ch[k]), 3) for k in CHANNEL_NAMES}
        return {
            "t": round(t, 3),
            "status": status,
            "lap": ls.lap,
            "lap_distance_m": round(pos["dist"], 1),
            "lap_fraction": round(pos["fraction"], 4),
            "sector": self.track.sector_of(pos["dist"]),
            "in_pit": pos["in_pit"],
            "pit_phase": pos["pit_phase"],
            "driver": ls.driver,
            "stint": ls.stint,
            "stint_lap": ls.stint_lap,
            "tyre_age_laps": round(age, 2),
            "tyre_compound": ls.tyre_compound,
            "weather": wx,
            "failure": (
                {
                    "type": failed_fault.type,
                    "mode": failed_fault.spec.failure_mode,
                    "t": self.failure_time,
                }
                if failed_fault
                else None
            ),
            "channels": channels,
        }

    def frames_range(self, t0: float, t1: float, dt: float) -> pd.DataFrame:
        """Sampled channels over [t0, t1] - handy for charts and model training."""
        if dt <= 0:
            raise ValueError("dt must be > 0")
        rows = []
        for t in np.arange(t0, t1 + dt / 2, dt):
            f = self.frame_at(float(t))
            rows.append(
                {
                    "t": f["t"],
                    "lap": f["lap"],
                    "status": f["status"],
                    "in_pit": f["in_pit"],
                    **f["channels"],
                }
            )
        return pd.DataFrame(rows)

    def truth_at(self, t: float) -> list[dict]:
        return [f.truth(t) for f in self.faults]

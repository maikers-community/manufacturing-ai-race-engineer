"""Strategy engine: turns the race situation at time t into ranked, explained pit options.

Inputs (all available to a real team at time t):
* real timing of every car up to t (rival pace, stints, predicted stops),
* our car's telemetry (energy level, consumption, tyres),
* the race flag and the neutralisation history,
* the (simulated) rain forecast feed,
* priors learned from Le Mans 2023.

The engine never sees the hidden fault truth, and never reads timing after t. It is an
advisor: it ranks options with their uncertainty and the reasons, and a human decides.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from app.strategy import measure as M
from app.strategy.field import CarSnapshot, FieldModel
from app.strategy.hazard import NeutralisationModel, public_state
from app.strategy.priors import get_priors
from app.strategy.rain import RainForecast
from app.strategy.simulator import (
    Params,
    SimCar,
    World,
    class_position,
    simulate_car,
)

DEFAULT_SAMPLES = 300
DEFAULT_HORIZON_S = 3 * 3600.0
GRID_DT = 30.0
CACHE_S = 10.0
MAX_OPTIONS = 10
CURRENT_RACE_WEIGHT = 2  # a stop measured in this race counts twice vs a historical one
GAIN_MIN_S = 3.0
CONFIDENCE_MIN = 0.6
OUTLOOK_LEADS_S = tuple(range(0, 3 * 3600 + 1, 600))


class StrategyEngine:
    def __init__(
        self,
        sim,
        priors: dict | None = None,
        samples: int = DEFAULT_SAMPLES,
        energy_source: str = "sensor",
    ):
        """energy_source: "sensor" = our car's virtual-energy telemetry (live use);
        "timing" = estimated from timing like a rival (back-tests: the synthetic energy
        sensor is scaled to the real stints, so it would leak the real team's decision)."""
        if energy_source not in ("sensor", "timing"):
            raise ValueError("energy_source must be 'sensor' or 'timing'")
        self.energy_source = energy_source
        self.sim = sim
        self.priors = priors or get_priors()
        self.samples = samples
        self.cls = sim.focus_class
        self.focus = sim.focus
        self.field = FieldModel(sim.timeline, self.priors, sim.weather, self.cls)
        self.hazard = NeutralisationModel(self.priors, sim.timeline)
        self.rain = RainForecast(sim.weather, self.priors, seed=sim.scenario.seed)
        self._cache: dict[float, dict] = {}
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- public
    def assess(self, t: float) -> dict:
        """Cached per 10 s of race time; computed at the start of the bucket (never later
        than t, so no information from after t is used)."""
        tb = float(np.floor(t / CACHE_S) * CACHE_S)
        with self._lock:
            if tb not in self._cache:
                if len(self._cache) > 256:
                    self._cache.clear()
                self._cache[tb] = self._compute(tb)
            out = dict(self._cache[tb])
        out["t"] = t
        return out

    # ------------------------------------------------------------ components
    def pit_loss_pools(self, t: float, class_lap: float) -> dict[str, np.ndarray]:
        """Historical pit losses (laps of progress) + those measured in this race so far."""
        prior = self.priors["pit"]["loss_laps"]
        now = [s for s in M.pit_stops(self.sim.timeline, self.cls, t) if -0.3 < s.lost_laps < 1.5]
        pools = {}
        for kind in ("green", "SC", "FCY"):
            obs = [
                s.lost_laps
                for s in now
                if s.kind == kind and (kind != "green" or (s.clean and not s.tyres))
            ]
            pools[kind] = np.asarray(list(prior[kind]) + obs * CURRENT_RACE_WEIGHT, float)
        return pools

    def params(self, t: float, class_lap: float, race_end: bool) -> Params:
        pr = self.priors
        a = pr["assumptions"]
        return Params(
            class_green_lap_s=class_lap,
            loss_laps=self.pit_loss_pools(t, class_lap),
            tyre_extra_s=float(pr["pit"]["tyre_extra_s"]),
            refuel_s=float(pr["pit"]["refuel_s_per_energy_lap"]),
            typical_refill=float(pr["pit"]["typical_refill_energy_laps"]),
            fuel_slope_s=float(pr["fuel_effect_s_per_lap"]),
            noise_sd_s=float(pr["lap_noise_sd_s"]),
            opp_bins=np.asarray(pr["opportunistic_pit"]["bins"], float),
            opp_prob={k: np.asarray(pr["opportunistic_pit"][k], float) for k in ("FCY", "SC")},
            rain_slick_penalty=float(a["rain_slick_penalty"]),
            rain_wet_penalty=float(a["rain_wet_penalty"]),
            dry_wet_penalty=float(a["dry_wet_penalty"]),
            weather_pit_prob=float(a["weather_pit_prob"]),
            tyre_max_age=int(2 * np.median(pr["stint_laps"])),
            speed_factor={k: float(v) for k, v in pr["speed_factor"].items()},
            race_end=race_end,
        )

    def focus_energy(self, t: float, snap: CarSnapshot) -> dict:
        """Energy state of our car from its telemetry (virtual energy sensor)."""
        lap_frac = snap.progress - snap.laps
        if self.energy_source == "timing":
            left = max(snap.budget - snap.energy_used, 0.0)
            per_lap = 100.0 / snap.budget
            return {
                "energy_pct": round(left * per_lap, 2),
                "per_lap_pct": round(per_lap, 3),
                "laps_left": round(left, 2),
                "max_extra_laps": max(int(np.floor(left - (1.0 - lap_frac))), 0),
                "budget": snap.budget,
                "used": snap.energy_used,
            }
        car = self.sim.car
        energy = float(car.frame_at(t)["channels"]["virtual_energy_pct"])
        done = [ls for ls in car.lap_states if ls.end <= t]
        cur = car.lap_state_at(t)
        stint_id = cur.stint if cur is not None else (done[-1].stint if done else 0)

        def green_use(sid: int) -> list[float]:
            return [
                ls.energy_used
                for ls in done
                if ls.stint == sid
                and ls.pit_time == 0
                and not ls.in_pit_at_line
                and ls.flag == "GF"
            ]

        use = green_use(stint_id) or green_use(stint_id - 1)
        per_lap = float(np.median(use)) if use else 100.0 / 12.0
        reserve = float(self.priors["assumptions"]["fuel_reserve_pct"])
        laps_left = max((energy - reserve) / per_lap, 0.0)
        # additional full laps possible after finishing the lap in progress
        extra = int(np.floor(laps_left - (1.0 - lap_frac)))
        return {
            "energy_pct": round(energy, 2),
            "per_lap_pct": round(per_lap, 3),
            "laps_left": round(laps_left, 2),
            "max_extra_laps": max(extra, 0),
            "budget": (100.0 - reserve) / per_lap,
            "used": max(100.0 - energy, 0.0) / per_lap,
        }

    def outlook(self, t: float, hz: dict, rain: dict) -> list[dict]:
        rates = hz["_rates"]
        total = sum(rates.values())
        wait = hz["expected_remaining_s"] or 0.0
        rain_p = {c["lead_s"]: c["p"] for c in rain["curve"]}
        out = []
        for lead in OUTLOOK_LEADS_S:
            exposure_h = max(lead - wait, 0.0) / 3600.0
            # chance that a *new* SC/FCY has started by then (the current one is shown apart)
            p_neutral = 1 - np.exp(-total * exposure_h)
            out.append(
                {
                    "lead_s": lead,
                    "t": t + lead,
                    "p_neutral_by": round(float(p_neutral), 3),
                    "p_rain": rain_p.get(lead),
                }
            )
        return out

    # ---------------------------------------------------------------- compute
    def _compute(self, t: float) -> dict:
        t_start = time.perf_counter()
        sim = self.sim
        frozen = sim._frozen()
        snaps = self.field.snapshot(t, frozen=frozen, focus=self.focus)
        me = next(s for s in snaps if s.car == self.focus)
        class_lap = self.field.class_green_lap(t)
        hz = self.hazard.state(t)
        rain = self.rain.summary(t)
        flag = sim.timeline.flag_at(t)
        pools = self.pit_loss_pools(t, class_lap)
        loss_now = {k: _loss_summary(v * class_lap) for k, v in pools.items()}
        situation = {
            "flag": flag,
            "flag_kind": M.flag_kind(flag),
            "neutralisation": public_state(hz),
            "rain": rain,
            "pit_loss_s": loss_now,
            "class_green_lap_s": round(class_lap, 3),
        }
        base = {
            "t": t,
            "as_of_t": t,
            "model": {
                "priors_from": self.priors["trained_on"],
                "class": self.cls,
                "samples": self.samples,
                "energy_source": self.energy_source,
            },
            "situation": situation,
            "outlook": self.outlook(t, hz, rain),
            "rivals": [s.to_dict() for s in snaps],
            "assumptions": assumptions_text(self.priors),
        }
        failed = sim.failure_time is not None and t >= sim.failure_time
        if failed or me.status != "running":
            return {
                **base,
                "focus": {"car": self.focus, "status": "retired" if failed else me.status},
                "options": [],
                "recommendation": {
                    "action": "NONE",
                    "headline": "Our car is out of the race - no strategy decisions left.",
                    "confidence": None,
                    "reasons": [],
                },
                "compute_ms": round((time.perf_counter() - t_start) * 1000),
            }

        energy = self.focus_energy(t, me)
        # the scheduled race length (not the recorded finish, which is future data)
        remaining = sim.race.dataset.scheduled_s - t
        horizon = min(DEFAULT_HORIZON_S, remaining)
        race_end = remaining <= DEFAULT_HORIZON_S
        focus_info = {
            "car": self.focus,
            "status": "in_pit" if me.in_pit else "running",
            "laps": me.laps,
            "class_position": me.position,
            "pace_s": me.pace_s,
            "stint_laps": me.stint_laps,
            "tyre_age_laps": me.tyre_age_laps,
            "compound": me.compound,
            **{k: v for k, v in energy.items() if k not in ("budget", "used")},
        }
        if me.in_pit or horizon < 600:
            why = (
                "Car is in the pit lane - next decision after the out-lap."
                if me.in_pit
                else "Less than 10 minutes left - nothing to decide."
            )
            return {
                **base,
                "focus": focus_info,
                "options": [],
                "recommendation": {
                    "action": "NONE",
                    "headline": why,
                    "confidence": None,
                    "reasons": [],
                },
                "compute_ms": round((time.perf_counter() - t_start) * 1000),
            }

        n = self.samples
        steps = int(np.ceil(horizon / GRID_DT))
        seed = [int(sim.scenario.seed), int(t)]
        rng = np.random.default_rng(seed + [1])
        codes, ids = self.hazard.sample(rng, t, n, steps, GRID_DT)
        world = World(t, GRID_DT, codes, ids, self.rain.sample(t, n, steps, GRID_DT))
        p = self.params(t, class_lap, race_end)
        world.set_speed(p.speed_factor)

        rivals = [s for s in snaps if s.car != self.focus]
        rival_scores = []
        for r in rivals:
            if r.status != "running":
                rival_scores.append(np.full(n, float(r.laps)))
                continue
            res = simulate_car(world, _sim_car(r), p, seed + [_car_seed(r.car)])
            rival_scores.append(res.score)
        rivals_m = np.column_stack(rival_scores) if rival_scores else np.zeros((n, 0))

        my = SimCar(
            car=self.focus,
            progress=me.progress,
            pace_s=me.pace_s,
            stint_laps=me.stint_laps,
            energy_used=energy["used"],
            budget=energy["budget"],
            budget_sd=0.0,  # our own energy is measured, not guessed
            compound=me.compound,
            tyre_age=me.tyre_age_laps,
        )
        my_seed = seed + [_car_seed(self.focus)]
        plan_res = simulate_car(world, my, p, my_seed, commit=True)
        next_lap = me.laps + 1
        window_lap = next_lap + energy["max_extra_laps"]
        plan_label = (
            "Box this lap - energy window ends"
            if window_lap == next_lap
            else f"Stay out - box lap {window_lap} (end of energy window)"
        )
        options = [
            _option_summary("plan", plan_label, window_lap, plan_res, plan_res, rivals_m, me.pace_s)
        ]
        # boxing on the window lap itself *is* the plan
        for k in range(min(energy["max_extra_laps"], MAX_OPTIONS)):
            lap = next_lap + k
            res = simulate_car(world, my, p, my_seed, plan_lap=lap, commit=True)
            label = (
                "Box this lap" if k == 0 else f"Box in {k} lap{'s' if k > 1 else ''} (lap {lap})"
            )
            options.append(
                _option_summary(f"box_{k}", label, lap, res, plan_res, rivals_m, me.pace_s)
            )

        rec = recommend(options, situation, energy, rivals, me, hz)
        return {
            **base,
            "focus": focus_info,
            "horizon_s": horizon,
            "race_end_in_horizon": race_end,
            "options": options,
            "recommendation": rec,
            "compute_ms": round((time.perf_counter() - t_start) * 1000),
        }


# ------------------------------------------------------------------ helpers
def _car_seed(car: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(car))


def _sim_car(s: CarSnapshot) -> SimCar:
    return SimCar(
        car=s.car,
        progress=s.progress,
        pace_s=s.pace_s,
        stint_laps=s.stint_laps,
        energy_used=s.energy_used,
        budget=s.budget,
        budget_sd=s.budget_sd,
        compound=s.compound,
        tyre_age=s.tyre_age_laps,
    )


def _loss_summary(x: np.ndarray) -> dict:
    return {
        "median": round(float(np.median(x)), 1),
        "p10": round(float(np.quantile(x, 0.1)), 1),
        "p90": round(float(np.quantile(x, 0.9)), 1),
        "n": int(len(x)),
    }


def _option_summary(oid, label, box_lap, res, plan, rivals_m, pace) -> dict:
    delta = (res.score - plan.score) * pace  # seconds, + = better than the plan
    pos = class_position(res.score, rivals_m)
    plan_pos = class_position(plan.score, rivals_m)
    codes = res.first_stop_code
    stopped = codes >= 0
    share = {
        name: round(float((codes[stopped] == c).mean()), 3) if stopped.any() else 0.0
        for c, name in ((0, "green"), (1, "FCY"), (2, "SC"))
    }
    return {
        "id": oid,
        "label": label,
        "box_lap": box_lap,
        "delta_s": {
            "mean": round(float(delta.mean()), 1),
            "p10": round(float(np.quantile(delta, 0.1)), 1),
            "p50": round(float(np.median(delta)), 1),
            "p90": round(float(np.quantile(delta, 0.9)), 1),
        },
        "p_better": round(float((delta > 0.5).mean()), 3),
        "p_worse": round(float((delta < -0.5).mean()), 3),
        "expected_position": round(float(pos.mean()), 2),
        "p_position_gain": round(float((pos < plan_pos).mean()), 3),
        "p_position_loss": round(float((pos > plan_pos).mean()), 3),
        "position_dist": {str(int(k)): round(float((pos == k).mean()), 3) for k in np.unique(pos)},
        "first_stop_flag_share": share,
        "stops_mean": round(float(res.stops.mean()), 2),
    }


def recommend(options, situation, energy, rivals, me, hz) -> dict:
    plan = options[0]
    boxes = options[1:]
    best = max(boxes, key=lambda o: o["delta_s"]["mean"]) if boxes else plan
    act_on_best = (
        best is not plan
        and best["delta_s"]["mean"] >= GAIN_MIN_S
        and best["p_better"] >= CONFIDENCE_MIN
    )
    kind = situation["flag_kind"]
    loss = situation["pit_loss_s"]
    reasons = []
    if kind in ("SC", "FCY"):
        name = "Safety car" if kind == "SC" else "Full course yellow"
        reasons.append(
            f"{name} now: a stop typically costs ~{loss[kind]['median']:.0f}s instead of "
            f"~{loss['green']['median']:.0f}s under green"
            + (
                f", but 1 in 10 lost {loss[kind]['p90']:.0f}s+ (missed the safety-car train)."
                if kind == "SC" and loss[kind]["p90"] > loss["green"]["median"]
                else "."
            )
        )
    else:
        p30 = hz["prob_within"]["1800"]["any"]
        reasons.append(
            f"Green flag: a stop costs ~{loss['green']['median']:.0f}s. "
            f"P(safety car or FCY in the next 30 min) = {p30:.0%}."
        )
    share = plan["first_stop_flag_share"]
    neutral_share = share.get("SC", 0) + share.get("FCY", 0)
    reasons.append(
        f"Energy for {energy['laps_left']:.1f} more laps; if we stay out, "
        f"{neutral_share:.0%} of simulated futures give us a cheaper stop under SC/FCY."
    )
    r = situation["rain"]
    if r["raining_now"] or r["p_rain_within"]["3600"] >= 0.15:
        reasons.append(
            ("Raining now. " if r["raining_now"] else "")
            + f"Rain chance in the next hour: {r['p_rain_within']['3600']:.0%} (forecast feed)."
        )
    near = sorted(
        (c for c in rivals if c.status == "running" and c.gap_s is not None and abs(c.gap_s) < 90),
        key=lambda c: abs(c.gap_s),
    )[:3]
    for c in near:
        side = "ahead" if c.gap_s > 0 else "behind"
        if c.in_pit:
            when = "now (in pit lane)"
        elif c.next_pit_lap_lo == c.next_pit_lap_hi:
            when = f"on lap {c.next_pit_lap_lo}"
        else:
            when = f"lap {c.next_pit_lap_lo}-{c.next_pit_lap_hi}"
        reasons.append(f"#{c.car} {abs(c.gap_s):.0f}s {side}: expected to pit {when}.")

    if plan["box_lap"] == me.laps + 1:
        action = "BOX_NOW"
        headline = (
            f"Box this lap - energy for only {energy['laps_left']:.1f} more laps "
            "(end of the energy window)."
        )
        chosen, conf = plan, 1.0
    elif act_on_best:
        action = "BOX_NOW" if best["box_lap"] == me.laps + 1 else "BOX_EARLY"
        d = best["delta_s"]
        headline = (
            f"{best['label']}: expected gain {d['mean']:+.0f}s vs staying out "
            f"(80% range {d['p10']:+.0f} to {d['p90']:+.0f}s)."
        )
        chosen, conf = best, best["p_better"]
    else:
        action = "STAY_OUT"
        d = best["delta_s"]
        headline = (
            f"Stay out and follow the plan (box lap {me.laps + 1 + energy['max_extra_laps']}). "
            + (
                f"Best alternative: {best['label'].lower()} ({d['mean']:+.0f}s, "
                f"better in {best['p_better']:.0%} of futures)."
                if best is not plan
                else ""
            )
        )
        chosen = plan
        conf = 1.0 - best["p_better"] if best is not plan else None
    return {
        "action": action,
        "option_id": chosen["id"],
        "headline": headline.strip(),
        "confidence": None if conf is None else round(float(conf), 3),
        "reasons": reasons,
        "advisory": "Advisory only - the race engineer and strategist decide.",
    }


def assumptions_text(priors: dict) -> list[str]:
    a = priors["assumptions"]
    sf = priors["speed_factor"]
    return [
        f"Pit loss, stint lengths, SC/FCY rate and durations, reactions to SC/FCY: learned from "
        f"{priors['trained_on']} (Hypercar), updated with this race up to now.",
        f"Fuel burn makes laps {abs(priors['fuel_effect_s_per_lap']):.2f}s/lap faster through a "
        f"stint; tyre age effect measured as {priors['tyre_age_s_per_lap']:+.3f}s/lap "
        "(negligible).",
        f"Field speed under SC {sf['SC']:.0%} and FCY {sf['FCY']:.0%} of green pace "
        "(gaps are kept in green-equivalent time; SC train bunching is not modelled).",
        f"Energy use scales with pace squared, so SC laps stretch a stint; our energy from the "
        f"car's virtual-energy sensor, rivals' from their own stint history. Reserve "
        f"{a['fuel_reserve_pct']:.0f}%.",
        f"Rain: slicks +{a['rain_slick_penalty']:.0%}, wets +{a['rain_wet_penalty']:.0%} in the "
        f"wet, wets +{a['dry_wet_penalty']:.0%} on a dry track (assumed, no labelled data).",
        "Rain forecast: simulated feed from the real rain record with lead-time dependent error.",
        "Outcome = laps of progress at the horizon minus the share of the next stop still owed.",
    ]

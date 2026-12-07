"""Safety-car / FCY probability.

Neutralisations are modelled as a Poisson process per green-flag hour. The rate starts
from the historical race (Le Mans 2023) and is updated with what has happened in this
race so far (a Gamma-Poisson update, where the history counts as one full race). Their
durations are drawn from all durations seen so far (history + this race). While a
neutralisation is running, its remaining time comes from the durations that lasted at
least as long as the current one.

Incidents are not predictable from timing data, so this is a calibrated base rate, not a
prediction of a specific crash. Its job is to price the *option value* of waiting.
"""

from __future__ import annotations

import numpy as np

from app.sim.timeline import RaceTimeline
from app.strategy import measure as M

KINDS = ("FCY", "SC")
CODE = {"green": 0, "FCY": 1, "SC": 2}
HORIZONS_S = (900, 1800, 3600, 7200)


class NeutralisationModel:
    def __init__(self, priors: dict, tl: RaceTimeline):
        self.priors = priors
        self.tl = tl
        nz = priors["neutral"]
        self.prior_hours = float(nz["green_hours"])
        self.prior_count = {k: float(nz[k]["count"]) for k in KINDS}
        self.prior_durations = {k: list(map(float, nz[k]["durations_s"])) for k in KINDS}

    def state(self, t: float) -> dict:
        events = M.neutralisations(self.tl, t)
        green_h = M.green_seconds(self.tl, t) / 3600.0
        observed = {k: sum(e["kind"] == k for e in events) for k in KINDS}
        rates = {
            k: (self.prior_count[k] + observed[k]) / (self.prior_hours + green_h) for k in KINDS
        }
        durations = {
            k: self.prior_durations[k]
            + [e["duration_s"] for e in events if e["kind"] == k and e["end"] is not None]
            for k in KINDS
        }
        current = events[-1] if events and events[-1]["end"] is None else None
        since = t - current["start"] if current else 0.0
        total = sum(rates.values())
        prob = {}
        for h in HORIZONS_S:
            # while neutralised, a new one can only start after the current one ends
            wait = self._expected_remaining(durations, current["kind"], since) if current else 0
            exposure_h = max(h - wait, 0.0) / 3600.0
            prob[str(h)] = {
                "SC": 1 - np.exp(-rates["SC"] * exposure_h),
                "FCY": 1 - np.exp(-rates["FCY"] * exposure_h),
                "any": 1 - np.exp(-total * exposure_h),
            }
        return {
            "current": current["kind"] if current else None,
            "current_since_s": round(since, 1) if current else None,
            "expected_remaining_s": round(
                self._expected_remaining(durations, current["kind"], since), 0
            )
            if current
            else None,
            "rate_per_hour": {k: round(v, 4) for k, v in rates.items()},
            "observed": observed,
            "green_hours": round(green_h, 2),
            "prior": {"race": self.priors["trained_on"], "count": self.prior_count},
            "prob_within": {
                h: {k: round(float(v), 4) for k, v in p.items()} for h, p in prob.items()
            },
            "_durations": durations,
            "_rates": rates,
        }

    @staticmethod
    def _remaining_pool(durations: dict, kind: str, since: float) -> np.ndarray:
        d = np.asarray(durations[kind], float)
        longer = d[d > since] - since
        if len(longer) == 0:  # longer than anything seen: assume about as long again
            return np.array([max(since * 0.5, 120.0)])
        return longer

    def _expected_remaining(self, durations: dict, kind: str, since: float) -> float:
        return float(np.mean(self._remaining_pool(durations, kind, since)))

    def sample(
        self, rng: np.random.Generator, t: float, n: int, steps: int, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample flag paths on a time grid: codes (n, steps) 0 green / 1 FCY / 2 SC, and a
        neutralisation id per cell (so a car is only counted once per period)."""
        st = self.state(t)
        rates, durations = st["_rates"], st["_durations"]
        total = sum(rates.values())
        p_sc = rates["SC"] / total if total > 0 else 0.5
        codes = np.zeros((n, steps), np.int8)
        ids = np.zeros((n, steps), np.int32)
        horizon = steps * dt
        for i in range(n):
            pos, pid = 0.0, 0
            if st["current"]:
                rem = float(
                    rng.choice(
                        self._remaining_pool(durations, st["current"], st["current_since_s"])
                    )
                )
                pid += 1
                a, b = 0, min(int(np.ceil(rem / dt)), steps)
                codes[i, a:b] = CODE[st["current"]]
                ids[i, a:b] = pid
                pos = rem
            while total > 0:
                pos += rng.exponential(3600.0 / total)
                if pos >= horizon:
                    break
                kind = "SC" if rng.random() < p_sc else "FCY"
                dur = float(rng.choice(durations[kind])) * rng.uniform(0.8, 1.2)
                pid += 1
                a, b = int(pos / dt), min(int(np.ceil((pos + dur) / dt)), steps)
                codes[i, a:b] = CODE[kind]
                ids[i, a:b] = pid
                pos += dur
        return codes, ids


def public_state(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.startswith("_")}

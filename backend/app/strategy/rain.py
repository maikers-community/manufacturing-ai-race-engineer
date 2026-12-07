"""Rain forecast feed.

Teams buy professional short-range forecasts (radar nowcasts); no archive of the forecasts
issued during Le Mans 2024 is public. So, like the car's sensors, the forecast is
*simulated* from the real data: an ensemble of possible futures built from the real
trackside rain record with realistic errors.

* timing error: each ensemble member shifts the real rain timeline by a random error that
  grows with lead time (sd 5 min + 25% of the lead time);
* loss of skill: with increasing lead time, members are progressively replaced by
  climatology (random showers with no relation to the real weather);
* the present is observed exactly (it is raining or not at the track now).

The forecast is reissued every 10 minutes. It is the only part of the strategy engine
that is derived from the future of the real race, which is exactly what a forecast is;
the engine never reads the real weather after t directly.
"""

from __future__ import annotations

import numpy as np

from app.sim.weather import WeatherModel

ISSUE_EVERY_S = 600.0
BASE_TIMING_SD_S = 300.0
TIMING_SD_PER_LEAD = 0.25
SKILL_HORIZON_S = 4 * 3600.0
MEMBERS = 200
LEADS_S = tuple(range(0, 3 * 3600 + 1, 600))
WINDOWS_S = (1800, 3600, 7200)


class RainForecast:
    def __init__(self, weather: WeatherModel, priors: dict, seed: int = 0):
        self.weather = weather
        a = priors["assumptions"]
        self.clim_frac = float(a["rain_climatology_frac"])
        self.clim_shower_s = float(a["rain_mean_shower_s"])
        self.seed = seed
        self._t = weather.t
        self._wet = weather.rain > 0

    def raining(self, t: float) -> bool:
        i = int(np.clip(np.searchsorted(self._t, t, side="right") - 1, 0, len(self._t) - 1))
        return bool(self._wet[i])

    def _truth(self, times: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(self._t, times, side="right") - 1, 0, len(self._t) - 1)
        return self._wet[i]

    def issue_time(self, t: float) -> float:
        return float(np.floor(t / ISSUE_EVERY_S) * ISSUE_EVERY_S)

    def _climatology(self, rng: np.random.Generator, n: int, leads: np.ndarray) -> np.ndarray:
        """Random showers: a two-state Markov chain with the climatological wet fraction."""
        dt = float(leads[1] - leads[0]) if len(leads) > 1 else 600.0
        p_stop = min(dt / self.clim_shower_s, 1.0)
        p_start = min(p_stop * self.clim_frac / (1 - self.clim_frac), 1.0)
        out = np.zeros((n, len(leads)), bool)
        state = rng.random(n) < self.clim_frac
        for j in range(len(leads)):
            out[:, j] = state
            u = rng.random(n)
            state = np.where(state, u >= p_stop, u < p_start)
        return out

    def members(self, t: float, leads: np.ndarray, n: int = MEMBERS) -> np.ndarray:
        """Ensemble (n, len(leads)) of rain yes/no at t + lead, as issued at time t."""
        t_issue = self.issue_time(t)
        rng = np.random.default_rng([self.seed, int(t_issue), 31])
        leads = np.asarray(leads, float)
        abs_t = t + leads
        lead_from_issue = abs_t - t_issue
        err = rng.standard_normal(n)[:, None] * (
            BASE_TIMING_SD_S + TIMING_SD_PER_LEAD * lead_from_issue[None, :]
        )
        shifted = self._truth((abs_t[None, :] + err).ravel()).reshape(n, len(leads))
        clim = self._climatology(rng, n, leads)
        skill_u = rng.random(n)[:, None]
        use_clim = np.minimum(lead_from_issue / SKILL_HORIZON_S, 0.85)[None, :] > skill_u
        out = np.where(use_clim, clim, shifted)
        now = self.raining(t)
        out[:, leads <= 0] = now
        return out

    def summary(self, t: float) -> dict:
        leads = np.asarray(LEADS_S, float)
        fine = np.arange(0, max(WINDOWS_S) + 1, 120.0)
        m = self.members(t, fine)
        p_any = {
            str(w): round(float(m[:, (fine > 0) & (fine <= w)].any(axis=1).mean()), 3)
            for w in WINDOWS_S
        }
        curve = self.members(t, leads).mean(axis=0)
        return {
            "raining_now": self.raining(t),
            "issued_t": self.issue_time(t),
            "p_rain_within": p_any,
            "curve": [
                {"lead_s": int(lead), "p": round(float(p), 3)}
                for lead, p in zip(leads, curve, strict=True)
            ],
            "source": "simulated forecast feed (real rain record + lead-time dependent error)",
        }

    def sample(self, t: float, n: int, steps: int, dt: float) -> np.ndarray:
        """Rain paths for the Monte Carlo: (n, steps) booleans on the simulation grid."""
        leads = np.arange(steps) * dt
        reps = int(np.ceil(n / MEMBERS))
        m = np.concatenate([self.members(t, leads)] * reps)[:n]
        return m

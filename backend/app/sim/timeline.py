"""Race timeline reconstructed from real timing data.

Answers "what is the race situation at elapsed time t?" for every car: laps completed,
positions (overall + class), gaps, pit status, stint, driver - plus the global track flag
and a stream of race events (pit in/out, driver changes, flag changes, finish).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FLAG_NAMES = {
    "GF": "GREEN",
    "SF": "SAFETY_CAR",
    "FCY": "FULL_COURSE_YELLOW",
    "SC": "SAFETY_CAR",
    "RF": "RED",
    "FF": "CHEQUERED",
}


@dataclass
class CarTrack:
    car: str
    cls: str
    team: str
    manufacturer: str
    laps: pd.DataFrame  # sorted by lap
    start: np.ndarray
    end: np.ndarray
    finished: bool
    status: str

    @property
    def last_end(self) -> float:
        return float(self.end[-1]) if len(self.end) else 0.0


@dataclass
class RaceEvent:
    t: float
    type: str
    car: str | None
    message: str
    data: dict

    def to_dict(self) -> dict:
        return {
            "t": round(self.t, 3),
            "type": self.type,
            "car": self.car,
            "message": self.message,
            "data": self.data,
        }


class RaceTimeline:
    def __init__(self, laps: pd.DataFrame, results: pd.DataFrame | None = None):
        if laps.empty:
            raise ValueError("No laps in dataset")
        self.laps = laps
        status_by_car: dict[str, str] = {}
        if results is not None and not results.empty:
            status_by_car = dict(zip(results["car"], results["status"], strict=False))

        self.cars: dict[str, CarTrack] = {}
        for car, g in laps.groupby("car", sort=False):
            g = g.sort_values("lap").reset_index(drop=True)
            finished = bool((g["flag"] == "FF").any())
            status = status_by_car.get(car) or ("Classified" if finished else "Retired")
            self.cars[car] = CarTrack(
                car=car,
                cls=str(g["class"].iloc[0]),
                team=str(g["team"].iloc[0]),
                manufacturer=str(g["manufacturer"].iloc[0]),
                laps=g,
                start=g["start_s"].to_numpy(float),
                end=g["elapsed_s"].to_numpy(float),
                finished=finished,
                status=status,
            )
        self.duration = float(laps["elapsed_s"].max())
        self._build_flag_periods()
        self._events = self._build_events()
        self._event_times = np.array([e.t for e in self._events])

    # ------------------------------------------------------------------ flags
    def _build_flag_periods(self, confirm: int = 3) -> None:
        """Turn per-crossing flags into clean periods.

        A flag change is confirmed once `confirm` consecutive line crossings (any car) show
        the new flag; this filters cars that cross just before/after the transition.
        """
        x = self.laps[["elapsed_s", "flag"]].sort_values("elapsed_s")
        times, flags = x["elapsed_s"].to_numpy(float), x["flag"].to_numpy(str)
        periods: list[tuple[float, str]] = [(0.0, "GF")]
        current, run_flag, run_len, run_start = "GF", None, 0, 0.0
        for t, f in zip(times, flags, strict=True):
            f = str(f)
            if f == current:
                run_flag, run_len = None, 0
                continue
            if f != run_flag:
                run_flag, run_len, run_start = f, 1, t
            else:
                run_len += 1
            if run_len >= confirm or f == "FF":
                periods.append((float(run_start), str(f)))
                current, run_flag, run_len = f, None, 0
        self.flag_periods = periods
        self._flag_times = np.array([p[0] for p in periods])

    def flag_at(self, t: float) -> str:
        i = int(np.searchsorted(self._flag_times, t, side="right")) - 1
        return self.flag_periods[max(i, 0)][1]

    # ----------------------------------------------------------------- events
    def _build_events(self) -> list[RaceEvent]:
        ev: list[RaceEvent] = []
        for i, (t, f) in enumerate(self.flag_periods[1:], start=1):
            prev = self.flag_periods[i - 1][1]
            ev.append(
                RaceEvent(
                    t,
                    "flag",
                    None,
                    f"{FLAG_NAMES.get(prev, prev)} -> {FLAG_NAMES.get(f, f)}",
                    {"from": prev, "to": f},
                )
            )
        for car, ct in self.cars.items():
            g = ct.laps
            for j in range(len(g)):
                row = g.iloc[j]
                if row["in_pit_at_line"]:
                    ev.append(
                        RaceEvent(
                            float(row["elapsed_s"]),
                            "pit_in",
                            car,
                            f"#{car} pits (end of lap {int(row['lap'])})",
                            {"lap": int(row["lap"])},
                        )
                    )
                if row["pit_time_s"] > 0:
                    t_out = float(row["start_s"] + row["pit_time_s"])
                    ev.append(
                        RaceEvent(
                            t_out,
                            "pit_out",
                            car,
                            f"#{car} leaves the pits ({row['pit_time_s']:.1f}s in pit lane)",
                            {"lap": int(row["lap"]), "pit_time_s": float(row["pit_time_s"])},
                        )
                    )
                if j > 0 and row["driver_number"] != g.iloc[j - 1]["driver_number"]:
                    ev.append(
                        RaceEvent(
                            float(row["start_s"]),
                            "driver_change",
                            car,
                            f"#{car} driver change -> {row['driver_name']}",
                            {"driver": row["driver_name"]},
                        )
                    )
            if not ct.finished:
                ev.append(
                    RaceEvent(
                        ct.last_end,
                        "retired",
                        car,
                        f"#{car} stops after lap {int(g['lap'].iloc[-1])} ({ct.status})",
                        {"laps": int(g["lap"].iloc[-1])},
                    )
                )
        ev.sort(key=lambda e: e.t)
        return ev

    def events_between(self, t0: float, t1: float, car: str | None = None) -> list[RaceEvent]:
        """Events with t0 < t <= t1 (optionally for one car + global events)."""
        lo = int(np.searchsorted(self._event_times, t0, side="right"))
        hi = int(np.searchsorted(self._event_times, t1, side="right"))
        out = self._events[lo:hi]
        if car is not None:
            out = [e for e in out if e.car in (None, car)]
        return out

    @property
    def events(self) -> list[RaceEvent]:
        return list(self._events)

    # -------------------------------------------------------------- car state
    def car_lap_index(self, car: str, t: float) -> int:
        """Index of the lap in progress at time t (== number of laps completed)."""
        return int(np.searchsorted(self.cars[car].end, t, side="right"))

    def car_state(self, car: str, t: float) -> dict:
        ct = self.cars[car]
        n_done = self.car_lap_index(car, t)
        g = ct.laps
        if n_done >= len(g):
            last = g.iloc[-1]
            status = "finished" if ct.finished else "retired"
            return {
                "car": car,
                "class": ct.cls,
                "team": ct.team,
                "manufacturer": ct.manufacturer,
                "laps": int(last["lap"]),
                "status": status,
                "in_pit": False,
                "lap_progress": 0.0,
                "track_progress": 0.0,
                "last_lap_s": float(last["lap_time_s"]),
                "last_cross_s": float(last["elapsed_s"]),
                "driver": last["driver_name"],
                "pit_stops": int((g["pit_time_s"] > 0).sum()),
                "stint_laps": self._stint_laps(g, len(g) - 1),
            }
        cur = g.iloc[n_done]
        since = t - float(cur["start_s"])
        in_pit = bool(cur["pit_time_s"] > 0 and since < cur["pit_time_s"])
        prev = g.iloc[n_done - 1] if n_done > 0 else None
        if prev is not None and prev["in_pit_at_line"] and since < 1.0:
            in_pit = True
        return {
            "car": car,
            "class": ct.cls,
            "team": ct.team,
            "manufacturer": ct.manufacturer,
            "laps": int(prev["lap"]) if prev is not None else 0,
            "status": "running",
            "in_pit": in_pit,
            "lap_progress": float(np.clip(since / max(cur["lap_time_s"], 1e-6), 0, 1)),
            # fraction of the lap driven on track (time spent in the pit lane excluded)
            "track_progress": float(
                np.clip(
                    (since - cur["pit_time_s"]) / max(cur["lap_time_s"] - cur["pit_time_s"], 1e-6),
                    0,
                    1,
                )
            ),
            "last_lap_s": float(prev["lap_time_s"]) if prev is not None else None,
            "last_cross_s": float(prev["elapsed_s"]) if prev is not None else 0.0,
            "driver": cur["driver_name"],
            # a stop counts from the moment the car is in the pit lane (out-lap carries it)
            "pit_stops": int((g["pit_time_s"].iloc[: n_done + 1] > 0).sum()),
            "stint_laps": self._stint_laps(g, n_done),
        }

    @staticmethod
    def _stint_laps(g: pd.DataFrame, idx: int) -> int:
        """Laps completed since the last pit stop, counting the lap at `idx`."""
        pits = np.flatnonzero(g["pit_time_s"].to_numpy()[: idx + 1] > 0)
        start = int(pits[-1]) if len(pits) else 0
        return idx - start

    def standings(
        self, t: float, cls: str | None = None, frozen: dict[str, float] | None = None
    ) -> list[dict]:
        """Classification at time t, ordered by laps completed then line-crossing time.

        `frozen` maps car -> time at which that car stopped (e.g. a simulated failure);
        such cars keep the laps they had at that moment and are marked retired.
        """
        frozen = frozen or {}
        states = []
        for c in self.cars:
            if c in frozen and t >= frozen[c]:
                s = self.car_state(c, frozen[c])
                s.update(status="retired", in_pit=False, lap_progress=0.0, track_progress=0.0)
                states.append(s)
            else:
                states.append(self.car_state(c, t))
        if cls:
            states = [s for s in states if s["class"] == cls]

        def key(s: dict):
            # retired cars sink below running cars with equal laps
            return (-s["laps"], s["status"] == "retired", s["last_cross_s"])

        states.sort(key=key)
        class_pos: dict[str, int] = {}
        leaders: dict[str, dict] = {}
        overall_leader = states[0] if states else None
        prev_by_class: dict[str, dict] = {}
        for i, s in enumerate(states, start=1):
            s["position"] = i
            class_pos[s["class"]] = class_pos.get(s["class"], 0) + 1
            s["class_position"] = class_pos[s["class"]]
            if s["status"] == "retired":
                # a stopped car has no meaningful time gap; it is just classified by laps
                s["gap_to_class_leader"] = s["interval"] = s["gap_to_leader"] = None
                continue
            leader = leaders.setdefault(s["class"], s)
            s["gap_to_class_leader"] = self._gap(leader, s)
            s["interval"] = (
                self._gap(prev_by_class[s["class"]], s) if s["class"] in prev_by_class else None
            )
            s["gap_to_leader"] = self._gap(overall_leader, s) if overall_leader else None
            prev_by_class[s["class"]] = s
        return states

    def _gap(self, ahead: dict, car: dict) -> dict | None:
        """Gap as {'laps': n} or {'seconds': x}, measured at the line on the same lap."""
        if ahead is car:
            return None
        k = car["laps"]
        if k == 0:
            return None
        ahead_track = self.cars[ahead["car"]]
        # laps the car ahead had completed when this car completed its k-th lap
        ahead_done = int(np.searchsorted(ahead_track.end, car["last_cross_s"], side="right"))
        if ahead_done - k >= 1:
            return {"laps": int(ahead_done - k)}
        idx = np.flatnonzero(ahead_track.laps["lap"].to_numpy() == k)
        secs = car["last_cross_s"] - float(ahead_track.end[idx[0]]) if len(idx) else float("nan")
        if not secs >= 0:
            # the car ahead completed lap k *after* us (e.g. we have since stopped in the
            # garage) or never did: they are ahead on laps, so show the lap difference
            return {"laps": max(int(ahead["laps"] - k), 1)}
        return {"seconds": round(secs, 3)}

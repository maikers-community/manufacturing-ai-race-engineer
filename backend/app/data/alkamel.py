"""Parsers for Al Kamel Systems timing CSVs (FIA WEC official timing format).

Al Kamel CSVs are ';' or ',' separated, carry a UTF-8 BOM, pad column names with spaces
and use several time notations ("45.985", "3:53.276", "0:01:15.371", "24:01'55.856").
"""

from __future__ import annotations

import io
import math
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


def parse_time(value: object) -> float:
    """Parse an Al Kamel time string to seconds. Empty/invalid -> NaN."""
    if value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace("'", ":")
    if not s:
        return math.nan
    try:
        total = 0.0
        for part in s.split(":"):
            total = total * 60 + float(part)
        return total
    except ValueError:
        return math.nan


def _read_csv_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return text


def _read_frame(path: Path) -> pd.DataFrame:
    text = _read_csv_text(path)
    first = text.splitlines()[0] if text else ""
    sep = ";" if first.count(";") > first.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    return df.apply(lambda col: col.str.strip())


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace("", np.nan), errors="coerce")


def _times(series: pd.Series) -> pd.Series:
    return series.map(parse_time).astype(float)


LAP_COLUMNS = [
    "car",
    "driver_number",
    "driver_name",
    "lap",
    "lap_time_s",
    "elapsed_s",
    "start_s",
    "time_of_day_s",
    "s1_s",
    "s2_s",
    "s3_s",
    "kph",
    "top_speed_kph",
    "pit_time_s",
    "in_pit_at_line",
    "flag",
    "class",
    "team",
    "manufacturer",
]


def load_laps(path: Path) -> pd.DataFrame:
    """Load an Al Kamel lap-analysis CSV into a tidy, typed DataFrame (one row per lap)."""
    df = _read_frame(path)
    out = pd.DataFrame()
    out["car"] = df["NUMBER"].astype(str)
    out["driver_number"] = _num(df["DRIVER_NUMBER"]).fillna(0).astype(int)
    out["driver_name"] = df.get("DRIVER_NAME", "")
    out["lap"] = _num(df["LAP_NUMBER"]).astype(int)
    out["lap_time_s"] = _times(df["LAP_TIME"])
    out["elapsed_s"] = _times(df["ELAPSED"])
    out["time_of_day_s"] = _times(df["HOUR"]) if "HOUR" in df else np.nan
    for i in (1, 2, 3):
        col = f"S{i}_SECONDS"
        out[f"s{i}_s"] = _num(df[col]) if col in df else _times(df[f"S{i}"])
    out["kph"] = _num(df["KPH"])
    out["top_speed_kph"] = _num(df["TOP_SPEED"]) if "TOP_SPEED" in df else np.nan
    out["pit_time_s"] = _times(df["PIT_TIME"]).fillna(0.0) if "PIT_TIME" in df else 0.0
    out["in_pit_at_line"] = df.get("CROSSING_FINISH_LINE_IN_PIT", "").eq("B")
    out["flag"] = df.get("FLAG_AT_FL", "GF").replace("", "GF")
    out["class"] = df.get("CLASS", "")
    out["team"] = df.get("TEAM", "")
    out["manufacturer"] = df.get("MANUFACTURER", "")

    out = out.dropna(subset=["lap_time_s", "elapsed_s"])
    out["start_s"] = out["elapsed_s"] - out["lap_time_s"]
    out = out.sort_values(["car", "lap"]).reset_index(drop=True)
    return out[LAP_COLUMNS]


def _f_to_c(series: pd.Series) -> pd.Series:
    return (series - 32.0) * 5.0 / 9.0


def load_weather(path: Path) -> pd.DataFrame:
    """Load trackside weather. Al Kamel reports temperatures in Fahrenheit; we convert to °C."""
    df = _read_frame(path)
    out = pd.DataFrame()
    out["time_utc_s"] = _num(df["TIME_UTC_SECONDS"])
    air = _num(df["AIR_TEMP"])
    track = _num(df["TRACK_TEMP"])
    # Heuristic guard: values above 60 can only be Fahrenheit for a race track.
    is_f = air.median() > 45
    out["air_temp_c"] = _f_to_c(air) if is_f else air
    out["track_temp_c"] = _f_to_c(track) if is_f else track
    out["humidity_pct"] = _num(df["HUMIDITY"])
    out["pressure_hpa"] = _num(df["PRESSURE"])
    out["wind_speed_kph"] = _num(df["WIND_SPEED"])
    out["wind_direction_deg"] = _num(df["WIND_DIRECTION"])
    out["rain_intensity"] = _num(df["RAIN"]).fillna(0)
    return out.dropna(subset=["time_utc_s"]).sort_values("time_utc_s").reset_index(drop=True)


def load_results(path: Path) -> pd.DataFrame:
    df = _read_frame(path)
    out = pd.DataFrame()
    out["position"] = _num(df["POSITION"])
    out["car"] = df["NUMBER"].astype(str)
    out["team"] = df.get("TEAM", "")
    out["vehicle"] = df.get("VEHICLE", "")
    out["class"] = df.get("CLASS", "")
    out["status"] = df.get("STATUS", "")
    out["laps"] = _num(df["LAPS"])
    drivers = [c for c in df.columns if c.startswith("DRIVER_")]
    out["drivers"] = (
        df[drivers].apply(lambda r: [d for d in r if d], axis=1)
        if drivers
        else [[] for _ in range(len(df))]
    )
    return out


def race_start_utc(laps: pd.DataFrame, session_local: str, tz: str) -> float:
    """Estimate the race start (UTC epoch seconds) from lap crossing times.

    ``time_of_day_s - elapsed_s`` is constant (the local start time) for every lap; we take
    the median to be robust to the odd glitch, then attach the session's local date.
    """
    tod = (laps["time_of_day_s"] - laps["elapsed_s"]).dropna() % 86400
    if tod.empty:
        start_tod = int(session_local[8:10]) * 3600 + int(session_local[10:12]) * 60
    else:
        start_tod = float(tod.median())
    day = datetime.strptime(session_local[:8], "%Y%m%d").replace(tzinfo=ZoneInfo(tz))
    return (day + timedelta(seconds=start_tod)).timestamp()

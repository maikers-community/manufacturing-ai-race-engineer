"""Shared fixtures.

`mini_race_dir` writes a small synthetic race in the exact Al Kamel CSV format (BOM, padded
headers, trailing comma, time notations), so unit tests are fast and need no network.
Tests marked `realdata` use the real Le Mans files and are skipped if not downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import get_settings
from app.data.catalog import DATASETS

MINI_DATASET_ID = "wec-2024-le-mans-race"  # mini files are written under this id
RACE_START_LOCAL_S = 16 * 3600  # 16:00:00 local (CEST) == 14:00:00 UTC
RACE_START_UTC = 1718460000.0  # 2024-06-15T14:00:00Z
SC_WINDOW = (2300.0, 2950.0)
RAIN_WINDOW = (3000.0, 3600.0)


def fmt_time(seconds: float) -> str:
    """Al Kamel style: 45.985 / 3:53.276 / 1:31:31.065"""
    if seconds < 60:
        return f"{seconds:.3f}"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}:{s:06.3f}"
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:06.3f}"


def fmt_pit(seconds: float) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:06.3f}"


CARS = [
    # car, class, team, manufacturer, base lap, laps, pit laps(out-lap: pit seconds), drivers
    (
        "6",
        "HYPERCAR",
        "Porsche Penske Motorsport",
        "Porsche",
        212.0,
        30,
        {11: 75.0, 21: 90.0},
        ["Kevin ESTRE", "Andre LOTTERER", "Laurens VANTHOOR"],
    ),
    (
        "7",
        "HYPERCAR",
        "Toyota Gazoo Racing",
        "Toyota",
        211.0,
        30,
        {12: 74.0, 22: 76.0},
        ["Kamui KOBAYASHI", "Nyck DE VRIES"],
    ),
    ("91", "LMGT3", "Manthey EMA", "Porsche", 240.0, 15, {8: 80.0}, ["Richard LIETZ"]),
]


def build_laps(sep: str = ",") -> tuple[str, list[dict]]:
    header = [
        "NUMBER",
        " DRIVER_NUMBER",
        " LAP_NUMBER",
        " LAP_TIME",
        " LAP_IMPROVEMENT",
        " CROSSING_FINISH_LINE_IN_PIT",
        " S1",
        " S1_IMPROVEMENT",
        " S2",
        " S2_IMPROVEMENT",
        " S3",
        " S3_IMPROVEMENT",
        " KPH",
        " ELAPSED",
        " HOUR",
        "S1_LARGE",
        "S2_LARGE",
        "S3_LARGE",
        "TOP_SPEED",
        "DRIVER_NAME",
        "PIT_TIME",
        "CLASS",
        "GROUP",
        "TEAM",
        "MANUFACTURER",
        "FLAG_AT_FL",
        "S1_SECONDS",
        "S2_SECONDS",
        "S3_SECONDS",
        "",
    ]
    lines = [sep.join(header)]
    records = []
    for car, cls, team, manu, base, n_laps, pits, drivers in CARS:
        elapsed = 0.0
        driver_idx = 0
        for lap in range(1, n_laps + 1):
            pit = pits.get(lap, 0.0)
            if pit and lap > 15:
                driver_idx = (driver_idx + 1) % len(drivers)
            lt = base + (lap % 3) * 0.4 + pit
            flag = "GF"
            if SC_WINDOW[0] <= elapsed + lt <= SC_WINDOW[1]:
                lt += 110.0
                flag = "SF"
            if lap == n_laps and car != "91":
                flag = "FF"
            elapsed += lt
            in_pit_line = "B" if (lap + 1) in pits else ""
            on_track = lt - pit
            s1 = on_track * 0.16 + pit
            s2 = on_track * 0.38
            s3 = lt - s1 - s2
            kph = 13626 / lt * 3.6
            row = {
                "NUMBER": car,
                "DRIVER_NUMBER": str(driver_idx + 1),
                "LAP_NUMBER": str(lap),
                "LAP_TIME": fmt_time(lt),
                "CROSSING_FINISH_LINE_IN_PIT": in_pit_line,
                "S1": fmt_time(s1),
                "S2": fmt_time(s2),
                "S3": fmt_time(s3),
                "KPH": f"{kph:.1f}",
                "ELAPSED": fmt_time(elapsed),
                "HOUR": fmt_time(RACE_START_LOCAL_S + elapsed),
                "TOP_SPEED": "330.1",
                "DRIVER_NAME": drivers[driver_idx],
                "PIT_TIME": fmt_pit(pit) if pit else "",
                "CLASS": cls,
                "TEAM": team,
                "MANUFACTURER": manu,
                "FLAG_AT_FL": flag,
                "S1_SECONDS": f"{s1:.3f}",
                "S2_SECONDS": f"{s2:.3f}",
                "S3_SECONDS": f"{s3:.3f}",
            }
            records.append({**row, "_elapsed": elapsed, "_lap_time": lt, "_pit": pit})
            vals = [row.get(h.strip(), "0" if "IMPROVEMENT" in h else "") for h in header[:-1]]
            lines.append(sep.join(vals) + sep)
    return "\n".join(lines) + "\n", records


def build_weather(duration: float) -> str:
    lines = [
        "TIME_UTC_SECONDS,TIME_UTC_STR,AIR_TEMP,TRACK_TEMP,HUMIDITY,PRESSURE,WIND_SPEED,"
        "WIND_DIRECTION,RAIN,"
    ]
    t = -120.0
    while t <= duration + 120:
        rain = 2 if RAIN_WINDOW[0] <= t <= RAIN_WINDOW[1] else 0
        air_f = 68.0 + t / 3600.0 * 1.8  # 20 °C rising 1 °C per hour
        lines.append(
            f"{int(RACE_START_UTC + t)},x,{air_f:.2f},{air_f + 18:.2f},60,1002.0,12,180,{rain},"
        )
        t += 60
    return "\n".join(lines) + "\n"


def build_results() -> str:
    return (
        "POSITION,NUMBER,TEAM,DRIVER_1,DRIVER_2,DRIVER_3,DRIVER_4,VEHICLE,TYRES,CLASS,GROUP,"
        "DIVISION,STATUS,LAPS,TOTAL_TIME,GAP_FIRST,GAP_PREVIOUS,FL_LAPNUM,FL_TIME,FL_KPH,DRIVER_5,\n"
        "1,7,Toyota Gazoo Racing,Kamui KOBAYASHI,Nyck DE VRIES,,,Toyota GR010,M,HYPERCAR,H,,"
        "Classified,30,1:50'00.000,,,3,3'31.000,232.5,,\n"
        "2,6,Porsche Penske Motorsport,Kevin ESTRE,Andre LOTTERER,Laurens VANTHOOR,,Porsche 963,"
        "M,HYPERCAR,H,,Classified,30,1:50'30.000,30.000,30.000,3,3'32.000,231.4,,\n"
        "3,91,Manthey EMA,Richard LIETZ,,,,Porsche 911 GT3 R,G,LMGT3,,,Retired,15,,,,,,,,\n"
    )


@pytest.fixture(scope="session")
def mini_race_dir(tmp_path_factory) -> Path:
    """data dir containing raw/<dataset id>/... with the mini race."""
    data_dir = tmp_path_factory.mktemp("data")
    ds = DATASETS[MINI_DATASET_ID]
    d = ds.local_dir(data_dir / "raw")
    d.mkdir(parents=True)
    laps_csv, records = build_laps()
    duration = max(r["_elapsed"] for r in records)
    (d / ds.laps_file).write_bytes(b"\xef\xbb\xbf" + laps_csv.encode("utf-8"))
    (d / ds.weather_file).write_bytes(b"\xef\xbb\xbf" + build_weather(duration).encode("utf-8"))
    (d / ds.results_file).write_bytes(b"\xef\xbb\xbf" + build_results().encode("utf-8"))
    return data_dir


@pytest.fixture(scope="session")
def mini_raw_dir(mini_race_dir) -> Path:
    return mini_race_dir / "raw"


@pytest.fixture(scope="session")
def mini_scenarios_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("scenarios")
    base = {"dataset_id": MINI_DATASET_ID, "focus_car": "6", "seed": 3}
    scen = [
        {"id": "mini-clean", "name": "Mini clean", "faults": [], **base},
        {
            "id": "mini-cooling",
            "name": "Mini cooling leak",
            "start_at_s": 1000,
            **base,
            "faults": [{"type": "cooling_leak", "onset_s": 1200, "time_to_failure_s": 2400}],
        },
        {
            "id": "mini-drift",
            "name": "Mini sensor drift",
            **base,
            "faults": [
                {"type": "sensor_drift_coolant", "onset_s": 1200, "time_to_failure_s": 1200}
            ],
        },
    ]
    for s in scen:
        (d / f"{s['id']}.json").write_text(json.dumps(s), encoding="utf-8")
    return d


@pytest.fixture(scope="session")
def mini_race(mini_raw_dir):
    from app.data.catalog import get_dataset
    from app.sim.engine import load_race_files

    return load_race_files(get_dataset(MINI_DATASET_ID), mini_raw_dir)


@pytest.fixture
def api_env(monkeypatch, mini_race_dir, mini_scenarios_dir):
    """Point the app at the mini data + scenarios."""
    monkeypatch.setenv("DATA_DIR", str(mini_race_dir))
    monkeypatch.setenv("SCENARIOS_DIR", str(mini_scenarios_dir))
    get_settings.cache_clear()
    from app.sim import engine

    engine._cached_race.cache_clear()
    engine._cached_timeline.cache_clear()
    yield
    get_settings.cache_clear()
    engine._cached_race.cache_clear()
    engine._cached_timeline.cache_clear()


REAL_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def real_data_available(dataset_id: str = "wec-2024-le-mans-race") -> bool:
    return DATASETS[dataset_id].is_downloaded(REAL_RAW_DIR)

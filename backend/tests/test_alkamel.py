import math

import pytest

from app.data.alkamel import load_laps, load_results, load_weather, parse_time, race_start_utc
from app.data.catalog import DATASETS, get_dataset

from .conftest import MINI_DATASET_ID, RACE_START_UTC, build_laps


@pytest.mark.parametrize(
    "text,expected",
    [
        ("45.985", 45.985),
        ("3:53.276", 233.276),
        ("1:26.214", 86.214),
        ("0:01:15.371", 75.371),
        ("1:31:31.065", 5491.065),
        ("24:01'55.856", 24 * 3600 + 60 + 55.856),
        ("16:04:19.878", 16 * 3600 + 4 * 60 + 19.878),
        (" 3:30.541 ", 210.541),
        (12, 12.0),
    ],
)
def test_parse_time(text, expected):
    assert parse_time(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", None, "abc", "1:xx"])
def test_parse_time_invalid(text):
    assert math.isnan(parse_time(text))


def _ds_dir(raw):
    return DATASETS[MINI_DATASET_ID].local_dir(raw)


def test_load_laps_types_and_columns(mini_raw_dir):
    ds = get_dataset(MINI_DATASET_ID)
    laps = load_laps(_ds_dir(mini_raw_dir) / ds.laps_file)
    assert set(laps["car"]) == {"6", "7", "91"}
    assert laps["lap"].dtype.kind == "i"
    assert laps["lap_time_s"].dtype.kind == "f"
    car6 = laps[laps.car == "6"]
    assert len(car6) == 30
    # start + lap time == elapsed, and laps are contiguous
    assert ((car6["start_s"] + car6["lap_time_s"] - car6["elapsed_s"]).abs() < 1e-6).all()
    assert (
        car6["start_s"].iloc[1:].to_numpy() - car6["elapsed_s"].iloc[:-1].to_numpy() < 1e-3
    ).all()


def test_load_laps_pit_and_flags(mini_raw_dir):
    ds = get_dataset(MINI_DATASET_ID)
    laps = load_laps(_ds_dir(mini_raw_dir) / ds.laps_file)
    car6 = laps[laps.car == "6"].set_index("lap")
    assert car6.loc[11, "pit_time_s"] == pytest.approx(75.0)
    assert car6.loc[21, "pit_time_s"] == pytest.approx(90.0)
    assert car6.loc[5, "pit_time_s"] == 0.0
    assert bool(car6.loc[10, "in_pit_at_line"]) and bool(car6.loc[20, "in_pit_at_line"])
    assert not bool(car6.loc[11, "in_pit_at_line"])
    assert set(laps["flag"]) >= {"GF", "SF", "FF"}
    assert car6.loc[21, "driver_name"] == "Andre LOTTERER"


def test_load_laps_semicolon_and_cp1252(tmp_path):
    text, _ = build_laps(sep=";")
    text = text.replace("Andre LOTTERER", "André LOTTERER")
    p = tmp_path / "laps.csv"
    p.write_bytes(text.encode("cp1252"))  # not valid UTF-8
    laps = load_laps(p)
    assert "André LOTTERER" in set(laps["driver_name"])
    assert len(laps) == 75


def test_load_weather_converts_fahrenheit(mini_raw_dir):
    ds = get_dataset(MINI_DATASET_ID)
    w = load_weather(_ds_dir(mini_raw_dir) / ds.weather_file)
    first = w.iloc[0]
    assert first["air_temp_c"] == pytest.approx(20.0 - 120 / 3600, abs=0.05)
    assert first["track_temp_c"] == pytest.approx(first["air_temp_c"] + 10, abs=0.05)
    assert w["time_utc_s"].is_monotonic_increasing
    assert (w["rain_intensity"] > 0).any()


def test_load_results(mini_raw_dir):
    ds = get_dataset(MINI_DATASET_ID)
    r = load_results(_ds_dir(mini_raw_dir) / ds.results_file)
    assert list(r["car"]) == ["7", "6", "91"]
    assert list(r["status"]) == ["Classified", "Classified", "Retired"]
    assert r.iloc[1]["drivers"] == ["Kevin ESTRE", "Andre LOTTERER", "Laurens VANTHOOR"]


def test_race_start_utc(mini_raw_dir):
    ds = get_dataset(MINI_DATASET_ID)
    laps = load_laps(_ds_dir(mini_raw_dir) / ds.laps_file)
    # session date 2024-06-15 local (Europe/Paris, CEST = UTC+2), 16:00 -> 14:00Z
    assert race_start_utc(laps, ds.local_session_date, ds.timezone) == pytest.approx(
        RACE_START_UTC, abs=0.01
    )


def test_unknown_dataset():
    with pytest.raises(KeyError):
        get_dataset("nope")

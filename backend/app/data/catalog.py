"""Catalog of real race datasets.

Source: FIA WEC official timing (Al Kamel Systems), as republished in CSV form by the
open MotorsportDB project (https://github.com/tobi/imsa_data). The files are downloaded
on demand by ``python -m app.data.fetch`` and are NOT committed to this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MOTORSPORTDB_RAW = "https://raw.githubusercontent.com/tobi/imsa_data/main/data"


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    series: str
    year: int
    event_path: str  # path below data/<series>/<year>/
    session_prefix: str  # e.g. "202406151600-race-hour-24"
    results_file: str  # results file name (classification)
    timezone: str
    track_id: str
    default_focus_car: str
    description: str
    scheduled_s: float = 24 * 3600.0  # scheduled race length (known before the start)

    @property
    def laps_file(self) -> str:
        return f"{self.session_prefix}-laps.csv"

    @property
    def weather_file(self) -> str:
        return f"{self.session_prefix}-weather.csv"

    @property
    def files(self) -> list[str]:
        return [self.laps_file, self.weather_file, self.results_file]

    def url(self, filename: str) -> str:
        return f"{MOTORSPORTDB_RAW}/{self.series}/{self.year}/{self.event_path}/{filename}"

    def local_dir(self, raw_dir: Path) -> Path:
        return raw_dir / self.id

    def is_downloaded(self, raw_dir: Path) -> bool:
        d = self.local_dir(raw_dir)
        return all((d / f).exists() for f in self.files)

    @property
    def local_session_date(self) -> str:
        """Session start (local time) encoded in the prefix: YYYYMMDDHHMM."""
        return self.session_prefix[:12]


DATASETS: dict[str, Dataset] = {
    d.id: d
    for d in [
        Dataset(
            id="wec-2024-le-mans-race",
            name="24 Hours of Le Mans 2024 - Race",
            series="wec",
            year=2024,
            event_path="04-le-mans",
            session_prefix="202406151600-race-hour-24",
            results_file="202406151600-race-hour-24-results.csv",
            timezone="Europe/Paris",
            track_id="le-mans",
            default_focus_car="6",
            description=(
                "Full 24h race, 62 cars, every lap with sectors, pit stops, driver and flag "
                "status; trackside weather incl. rain. Two long safety-car periods and a "
                "night-time rain neutralisation."
            ),
        ),
        Dataset(
            id="wec-2023-le-mans-race",
            name="24 Hours of Le Mans 2023 - Race",
            series="wec",
            year=2023,
            event_path="04-le-mans",
            session_prefix="202306101600-race-hour-24",
            results_file="202306101600-race-results.csv",
            timezone="Europe/Paris",
            track_id="le-mans",
            default_focus_car="6",
            description="Centenary 24h race. Used as historical reference data in later phases.",
        ),
    ]
}


def get_dataset(dataset_id: str) -> Dataset:
    try:
        return DATASETS[dataset_id]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset '{dataset_id}'. Known: {sorted(DATASETS)}") from exc

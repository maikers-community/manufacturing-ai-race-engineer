"""Application settings, loaded from environment variables / backend/.env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    data_dir: Path = BACKEND_DIR / "data"
    scenarios_dir: Path = Path(__file__).resolve().parent / "scenarios"
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Used from Phase 6 (AI race engineer agent). Not needed for Phase 1.
    openai_api_key: str | None = None
    openai_model: str = "gpt-6-luna"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"


@lru_cache
def get_settings() -> Settings:
    return Settings()

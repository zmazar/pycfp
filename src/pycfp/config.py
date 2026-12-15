"""Application settings, overridable with PYCFP_* environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PYCFP_", env_file=".env", extra="ignore")

    data_dir: Path = PROJECT_ROOT / "data"
    db_url: str = ""  # default: sqlite file under data_dir

    # SportsDataverse call budget
    api_monthly_limit: int = 1000
    api_reserve: int = 100  # held back for current-season refreshes
    api_warn_fraction: float = 0.8
    current_season_ttl_hours: int = 12

    @property
    def raw_cache_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def database_url(self) -> str:
        if self.db_url:
            return self.db_url
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{(self.data_dir / 'pycfp.db').as_posix()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()

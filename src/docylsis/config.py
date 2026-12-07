"""Application settings, read from environment variables (prefix DOCYLSIS_) or a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCYLSIS_", env_file=".env", extra="ignore")

    db_url: str = "sqlite:///docylsis.db"
    log_level: str = "INFO"
    uploads_dir: Path = Path("uploads")
    max_upload_bytes: int = 20 * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()

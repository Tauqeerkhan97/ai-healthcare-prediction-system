"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    SECRET_KEY: str = "dev-secret-key-change-me-in-env-at-least-32-chars"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/healthcare_ai"
    ARTIFACTS_DIR: str = str(PROJECT_ROOT / "artifacts")

    MAX_IMAGE_SIZE_MB: int = 5
    MAX_SEQUENCE_POINTS: int = 500


settings = Settings()

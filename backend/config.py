"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _normalize_database_url(url: str) -> str:
    """Normalize hosted PostgreSQL URLs for SQLAlchemy + psycopg3."""
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://") and "+psycopg" not in url and "+psycopg2" not in url:
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def _default_sqlite_url() -> str:
    db_path = PROJECT_ROOT / "data" / "movies.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}"


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the FastAPI backend."""

    app_name: str = "CineMatch Movie Recommendation API"
    app_version: str = "1.0.0"
    project_root: Path = PROJECT_ROOT

    # Paths
    raw_movies_csv: Path = PROJECT_ROOT / "data" / "raw" / "tmdb_5000_movies.csv"
    raw_credits_csv: Path = PROJECT_ROOT / "data" / "raw" / "tmdb_5000_credits.csv"
    processed_movies_csv: Path = PROJECT_ROOT / "data" / "processed" / "movies_processed.csv"
    model_dir: Path = PROJECT_ROOT / "models"

    # Database (SQLite locally, PostgreSQL on Render)
    database_url: str = field(
        default_factory=lambda: _normalize_database_url(
            os.getenv("DATABASE_URL") or _default_sqlite_url()
        )
    )

    # External TMDB API
    tmdb_api_key: str = field(default_factory=lambda: os.getenv("TMDB_API_KEY", "").strip())
    tmdb_base_url: str = field(
        default_factory=lambda: os.getenv("TMDB_BASE_URL", "https://api.themoviedb.org/3").rstrip("/")
    )
    tmdb_image_base_url: str = field(
        default_factory=lambda: os.getenv("TMDB_IMAGE_BASE_URL", "https://image.tmdb.org/t/p/w500").rstrip("/")
    )

    # Server
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_cors_origins(os.getenv("CORS_ORIGINS", "*"))
    )

    # ML engine
    tfidf_max_features: int = field(
        default_factory=lambda: int(os.getenv("TFIDF_MAX_FEATURES", "8000"))
    )
    default_top_n: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_TOP_N", "10"))
    )

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def has_tmdb_key(self) -> bool:
        return bool(self.tmdb_api_key and self.tmdb_api_key != "your_tmdb_api_key_here")


settings = Settings()

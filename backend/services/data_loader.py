"""Idempotent dataset loading and recommender initialization."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.ml.preprocessing import preprocess_from_files
from backend.ml.recommender import ContentBasedRecommender
from backend.models import Movie

logger = logging.getLogger(__name__)


def _clean_opt_int(value: object) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _clean_opt_float(value: object) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_opt_str(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return text if text else None


def load_processed_dataframe(
    processed_csv: Path | None = None,
    raw_movies_csv: Path | None = None,
    raw_credits_csv: Path | None = None,
) -> pd.DataFrame | None:
    """Load `movies_processed.csv`, or build it from raw TMDB CSV files if present."""
    processed_path = processed_csv or settings.processed_movies_csv
    raw_movies = raw_movies_csv or settings.raw_movies_csv
    raw_credits = raw_credits_csv or settings.raw_credits_csv

    if processed_path.exists():
        logger.info("Loading processed dataset from %s", processed_path)
        return pd.read_csv(processed_path)

    if raw_movies.exists():
        logger.info("Preprocessing raw TMDB dataset from %s", raw_movies)
        return preprocess_from_files(
            movies_csv=raw_movies,
            credits_csv=raw_credits if raw_credits.exists() else None,
            output_csv=processed_path,
        )

    logger.warning(
        "No dataset found at %s or %s. Run `python scripts/download_dataset.py`.",
        processed_path,
        raw_movies,
    )
    return None


def seed_movies_into_db(db: Session, df: pd.DataFrame, force_update: bool = False) -> int:
    """Insert missing movies (or refresh all if `force_update`) into the database."""
    existing_count = db.scalar(select(func.count(Movie.id))) or 0
    if existing_count > 0 and not force_update:
        logger.info("Database already contains %d movies; skipping seed.", existing_count)
        return 0

    existing_ids = set(db.scalars(select(Movie.id)).all()) if existing_count > 0 else set()
    to_insert: list[dict] = []

    for row in df.to_dict(orient="records"):
        movie_id = int(row["id"])
        if movie_id in existing_ids and not force_update:
            continue

        payload = {
            "id": movie_id,
            "title": str(row.get("title", "")).strip(),
            "overview": _clean_opt_str(row.get("overview")) or "",
            "genres": _clean_opt_str(row.get("genres")) or "",
            "keywords": _clean_opt_str(row.get("keywords")) or "",
            "cast": _clean_opt_str(row.get("cast")) or "",
            "director": _clean_opt_str(row.get("director")) or "",
            "tagline": _clean_opt_str(row.get("tagline")) or "",
            "release_date": _clean_opt_str(row.get("release_date")),
            "release_year": _clean_opt_int(row.get("release_year")),
            "runtime": _clean_opt_float(row.get("runtime")),
            "vote_average": _clean_opt_float(row.get("vote_average")) or 0.0,
            "vote_count": _clean_opt_int(row.get("vote_count")) or 0,
            "popularity": _clean_opt_float(row.get("popularity")) or 0.0,
            "original_language": _clean_opt_str(row.get("original_language")) or "en",
            "budget": _clean_opt_float(row.get("budget")) or 0.0,
            "revenue": _clean_opt_float(row.get("revenue")) or 0.0,
            "poster_url": _clean_opt_str(row.get("poster_url")),
            "backdrop_url": _clean_opt_str(row.get("backdrop_url")),
            "tags": _clean_opt_str(row.get("tags")) or "",
        }
        if movie_id in existing_ids and force_update:
            existing = db.get(Movie, movie_id)
            if existing:
                for key, val in payload.items():
                    if key in ("poster_url", "backdrop_url") and val is None:
                        continue
                    setattr(existing, key, val)
        else:
            to_insert.append(payload)

    if to_insert:
        db.bulk_insert_mappings(Movie, to_insert)

    db.commit()
    logger.info("Seeded %d new movies into database.", len(to_insert))
    return len(to_insert)


def fit_recommender_from_db(db: Session, model: ContentBasedRecommender) -> int:
    """Load minimal ML columns from the database and fit the TF-IDF recommender."""
    rows = db.execute(select(Movie.id, Movie.title, Movie.tags)).all()
    if not rows:
        logger.warning("No movies in database; recommender remains empty.")
        return 0

    records = [{"id": r.id, "title": r.title, "tags": r.tags} for r in rows]
    model.fit_from_records(records)
    logger.info("Fitted TF-IDF recommender on %d movies.", len(records))
    return len(records)


def bootstrap_application(db: Session, model: ContentBasedRecommender) -> None:
    """Ensure movies are seeded in DB and the ML recommender is fitted."""
    existing_count = db.scalar(select(func.count(Movie.id))) or 0
    if existing_count == 0:
        df = load_processed_dataframe()
        if df is not None and not df.empty:
            seed_movies_into_db(db, df)

    fit_recommender_from_db(db, model)

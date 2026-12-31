"""Data cleaning and feature engineering for the TMDB 5000 dataset.

Transforms raw `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` into a
clean tabular DataFrame with a rich `tags` column combining overview,
genres, keywords, top cast members, director, and tagline for TF-IDF.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_json_names(raw_value: object, max_items: int | None = None) -> list[str]:
    """Parse a JSON/Python-literal list of dicts and extract `name` values."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return []
    if isinstance(raw_value, list):
        items = raw_value
    else:
        text = str(raw_value).strip()
        if not text:
            return []
        try:
            items = json.loads(text)
        except json.JSONDecodeError:
            try:
                items = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return []

    names: list[str] = []
    for entry in items:
        if isinstance(entry, dict) and entry.get("name"):
            names.append(str(entry["name"]).strip())
        elif isinstance(entry, str) and entry.strip():
            names.append(entry.strip())
        if max_items is not None and len(names) >= max_items:
            break
    return names


def extract_director(raw_crew: object) -> str:
    """Extract the director's name from the TMDB `crew` JSON column."""
    if raw_crew is None or (isinstance(raw_crew, float) and np.isnan(raw_crew)):
        return ""
    if isinstance(raw_crew, list):
        crew = raw_crew
    else:
        text = str(raw_crew).strip()
        if not text:
            return ""
        try:
            crew = json.loads(text)
        except json.JSONDecodeError:
            try:
                crew = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return ""

    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            return str(member.get("name", "")).strip()
    return ""


def _collapse_token(value: str) -> str:
    """Remove spaces inside multi-word entity tokens (e.g. 'Christopher Nolan' -> 'christophernolan').

    This prevents unrelated entities that share a first name from falsely
    boosting cosine similarity during TF-IDF vectorization.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", value.lower())
    return re.sub(r"\s+", "", cleaned)


def _clean_text(value: str) -> str:
    """Normalize free-text descriptions for TF-IDF."""
    if not value:
        return ""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", value.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def build_tags(
    overview: str,
    genres: list[str],
    keywords: list[str],
    cast: list[str],
    director: str,
    tagline: str = "",
) -> str:
    """Combine movie metadata features into a single weighted TF-IDF document.

    Genres and director are repeated once so they carry meaningful signal
    relative to longer plot overviews.
    """
    genre_tokens = [_collapse_token(g) for g in genres if g]
    keyword_tokens = [_collapse_token(k) for k in keywords if k]
    cast_tokens = [_collapse_token(c) for c in cast if c]
    director_token = [_collapse_token(director)] if director else []

    parts = [
        _clean_text(overview),
        _clean_text(tagline),
        " ".join(genre_tokens * 2),
        " ".join(keyword_tokens),
        " ".join(cast_tokens),
        " ".join(director_token * 2),
    ]
    return " ".join(part for part in parts if part).strip()


def _extract_year(release_date: object) -> int | None:
    if release_date is None or (isinstance(release_date, float) and np.isnan(release_date)):
        return None
    match = re.match(r"^(\d{4})", str(release_date).strip())
    return int(match.group(1)) if match else None


def preprocess_tmdb_dataframes(
    movies_df: pd.DataFrame,
    credits_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge, clean, and engineer ML features from raw TMDB DataFrames."""
    df = movies_df.copy()

    # Merge credits if supplied
    if credits_df is not None and not credits_df.empty:
        credits = credits_df.copy()
        if "movie_id" in credits.columns:
            credits = credits.rename(columns={"movie_id": "id"})
        merge_cols = [c for c in ["id", "cast", "crew"] if c in credits.columns]
        credits = credits[merge_cols].drop_duplicates(subset=["id"])
        df = df.merge(credits, on="id", how="left")
    else:
        if "cast" not in df.columns:
            df["cast"] = "[]"
        if "crew" not in df.columns:
            df["crew"] = "[]"

    # Ensure required columns exist
    for col, default in [
        ("overview", ""),
        ("tagline", ""),
        ("genres", "[]"),
        ("keywords", "[]"),
        ("original_language", "en"),
        ("release_date", ""),
        ("runtime", np.nan),
        ("vote_average", 0.0),
        ("vote_count", 0),
        ("popularity", 0.0),
        ("budget", 0.0),
        ("revenue", 0.0),
    ]:
        if col not in df.columns:
            df[col] = default

    df = df.dropna(subset=["id", "title"]).copy()
    df["id"] = df["id"].astype(int)
    df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

    df["title"] = df["title"].astype(str).str.strip()
    df["overview"] = df["overview"].fillna("").astype(str).str.strip()
    df["tagline"] = df["tagline"].fillna("").astype(str).str.strip()
    df["original_language"] = df["original_language"].fillna("en").astype(str).str.strip()
    df["release_date"] = df["release_date"].fillna("").astype(str).str.strip()
    df["release_year"] = df["release_date"].apply(_extract_year)

    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).round(2)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).round(3)
    df["budget"] = pd.to_numeric(df["budget"], errors="coerce").fillna(0.0)
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)

    # Parse structured JSON features
    genres_list = df["genres"].apply(lambda x: parse_json_names(x))
    keywords_list = df["keywords"].apply(lambda x: parse_json_names(x, max_items=15))
    cast_list = df["cast"].apply(lambda x: parse_json_names(x, max_items=5))
    director_series = df["crew"].apply(extract_director)

    processed = pd.DataFrame(
        {
            "id": df["id"],
            "title": df["title"],
            "overview": df["overview"],
            "genres": genres_list.apply(lambda items: "|".join(items)),
            "keywords": keywords_list.apply(lambda items: "|".join(items)),
            "cast": cast_list.apply(lambda items: "|".join(items)),
            "director": director_series,
            "tagline": df["tagline"],
            "release_date": df["release_date"].replace("", np.nan),
            "release_year": df["release_year"],
            "runtime": df["runtime"],
            "vote_average": df["vote_average"],
            "vote_count": df["vote_count"],
            "popularity": df["popularity"],
            "original_language": df["original_language"],
            "budget": df["budget"],
            "revenue": df["revenue"],
            "tags": [
                build_tags(ov, g, k, c, d, tg)
                for ov, g, k, c, d, tg in zip(
                    df["overview"], genres_list, keywords_list, cast_list, director_series, df["tagline"]
                )
            ],
        }
    )

    # Filter out rows with completely empty content tags
    processed = processed[processed["title"] != ""].reset_index(drop=True)
    return processed


def preprocess_from_files(
    movies_csv: Path,
    credits_csv: Path | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Load raw CSV files from disk, preprocess, and optionally persist."""
    movies_df = pd.read_csv(movies_csv)
    credits_df = pd.read_csv(credits_csv) if credits_csv and credits_csv.exists() else None
    processed = preprocess_tmdb_dataframes(movies_df, credits_df)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        processed.to_csv(output_csv, index=False)

    return processed

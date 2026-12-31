"""Unit tests for TMDB preprocessing and feature engineering."""

from __future__ import annotations

import json

from backend.ml.preprocessing import (
    build_tags,
    extract_director,
    parse_json_names,
    preprocess_tmdb_dataframes,
)


def test_parse_json_names_extracts_limited_items():
    raw = json.dumps([{"name": "Action"}, {"name": "Sci-Fi"}, {"name": "Drama"}])
    assert parse_json_names(raw) == ["Action", "Sci-Fi", "Drama"]
    assert parse_json_names(raw, max_items=2) == ["Action", "Sci-Fi"]
    assert parse_json_names(None) == []
    assert parse_json_names("invalid json") == []


def test_extract_director():
    crew = json.dumps(
        [
            {"job": "Producer", "name": "Emma Thomas"},
            {"job": "Director", "name": "Christopher Nolan"},
        ]
    )
    assert extract_director(crew) == "Christopher Nolan"
    assert extract_director(json.dumps([{"job": "Writer", "name": "Someone"}])) == ""
    assert extract_director(None) == ""


def test_build_tags_collapses_entity_spaces():
    tags = build_tags(
        overview="A dream heist movie.",
        genres=["Science Fiction", "Action"],
        keywords=["dream world"],
        cast=["Leonardo DiCaprio"],
        director="Christopher Nolan",
    )
    assert "sciencefiction" in tags
    assert "leonardodicaprio" in tags
    assert "christophernolan" in tags
    assert "dream" in tags


def test_preprocess_tmdb_dataframes(sample_raw_movies_df, sample_raw_credits_df):
    df = preprocess_tmdb_dataframes(sample_raw_movies_df, sample_raw_credits_df)
    assert len(df) == 6
    assert set(["id", "title", "genres", "cast", "director", "tags", "release_year"]).issubset(df.columns)

    inception = df.loc[df["id"] == 27205].iloc[0]
    assert inception["director"] == "Christopher Nolan"
    assert inception["release_year"] == 2010
    assert "Science Fiction" in inception["genres"]
    assert "Leonardo DiCaprio" in inception["cast"]

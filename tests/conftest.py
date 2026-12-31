"""Shared pytest fixtures using an isolated temporary SQLite database."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.database import Base, get_db
from backend.main import app
from backend.ml.preprocessing import preprocess_tmdb_dataframes
from backend.ml.recommender import recommender
from backend.services.data_loader import fit_recommender_from_db, seed_movies_into_db
from backend.services.tmdb_service import tmdb_service


@pytest.fixture(scope="session")
def sample_raw_movies_df() -> pd.DataFrame:
    rows = [
        {
            "id": 27205,
            "title": "Inception",
            "overview": "A thief who steals corporate secrets through dream-sharing technology is given the task of planting an idea into the mind of a CEO.",
            "tagline": "Your mind is the scene of the crime.",
            "genres": json.dumps([{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}, {"id": 12, "name": "Adventure"}]),
            "keywords": json.dumps([{"id": 1, "name": "dream"}, {"id": 2, "name": "subconscious"}, {"id": 3, "name": "heist"}]),
            "release_date": "2010-07-15",
            "runtime": 148,
            "vote_average": 8.4,
            "vote_count": 32000,
            "popularity": 95.5,
            "original_language": "en",
            "budget": 160000000,
            "revenue": 825532764,
        },
        {
            "id": 157336,
            "title": "Interstellar",
            "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
            "tagline": "Mankind was born on Earth. It was never meant to die here.",
            "genres": json.dumps([{"id": 12, "name": "Adventure"}, {"id": 18, "name": "Drama"}, {"id": 878, "name": "Science Fiction"}]),
            "keywords": json.dumps([{"id": 10, "name": "space travel"}, {"id": 11, "name": "wormhole"}, {"id": 12, "name": "time dilation"}]),
            "release_date": "2014-11-05",
            "runtime": 169,
            "vote_average": 8.4,
            "vote_count": 30000,
            "popularity": 90.2,
            "original_language": "en",
            "budget": 165000000,
            "revenue": 677471339,
        },
        {
            "id": 155,
            "title": "The Dark Knight",
            "overview": "Batman raises the stakes in his war on crime against the Joker in Gotham City.",
            "tagline": "Why So Serious?",
            "genres": json.dumps([{"id": 18, "name": "Drama"}, {"id": 28, "name": "Action"}, {"id": 80, "name": "Crime"}]),
            "keywords": json.dumps([{"id": 20, "name": "joker"}, {"id": 21, "name": "superhero"}, {"id": 22, "name": "gotham"}]),
            "release_date": "2008-07-16",
            "runtime": 152,
            "vote_average": 8.5,
            "vote_count": 29000,
            "popularity": 88.0,
            "original_language": "en",
            "budget": 185000000,
            "revenue": 1004558444,
        },
        {
            "id": 603,
            "title": "The Matrix",
            "overview": "A computer hacker learns from mysterious rebels about the true nature of his simulated dream reality.",
            "tagline": "Welcome to the Real World.",
            "genres": json.dumps([{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}]),
            "keywords": json.dumps([{"id": 30, "name": "virtual reality"}, {"id": 31, "name": "dream"}, {"id": 32, "name": "artificial intelligence"}]),
            "release_date": "1999-03-30",
            "runtime": 136,
            "vote_average": 8.2,
            "vote_count": 24000,
            "popularity": 80.1,
            "original_language": "en",
            "budget": 63000000,
            "revenue": 463517383,
        },
        {
            "id": 862,
            "title": "Toy Story",
            "overview": "Led by Woody, Andy's toys live happily in his room until Andy's birthday brings Buzz Lightyear onto the scene.",
            "tagline": "The adventure takes off!",
            "genres": json.dumps([{"id": 16, "name": "Animation"}, {"id": 35, "name": "Comedy"}, {"id": 10751, "name": "Family"}]),
            "keywords": json.dumps([{"id": 40, "name": "toy"}, {"id": 41, "name": "friendship"}, {"id": 42, "name": "childhood"}]),
            "release_date": "1995-10-30",
            "runtime": 81,
            "vote_average": 8.0,
            "vote_count": 17000,
            "popularity": 65.4,
            "original_language": "en",
            "budget": 30000000,
            "revenue": 373554033,
        },
        {
            "id": 863,
            "title": "Toy Story 2",
            "overview": "While Andy is away at summer camp, Woody is stolen by a toy collector and Buzz Lightyear sets out to rescue him.",
            "tagline": "The toys are back in town.",
            "genres": json.dumps([{"id": 16, "name": "Animation"}, {"id": 35, "name": "Comedy"}, {"id": 10751, "name": "Family"}]),
            "keywords": json.dumps([{"id": 40, "name": "toy"}, {"id": 41, "name": "friendship"}, {"id": 43, "name": "rescue"}]),
            "release_date": "1999-10-30",
            "runtime": 92,
            "vote_average": 7.6,
            "vote_count": 12000,
            "popularity": 60.0,
            "original_language": "en",
            "budget": 90000000,
            "revenue": 497366869,
        },
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def sample_raw_credits_df() -> pd.DataFrame:
    rows = [
        {
            "movie_id": 27205,
            "title": "Inception",
            "cast": json.dumps([{"name": "Leonardo DiCaprio"}, {"name": "Joseph Gordon-Levitt"}, {"name": "Elliot Page"}]),
            "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
        },
        {
            "movie_id": 157336,
            "title": "Interstellar",
            "cast": json.dumps([{"name": "Matthew McConaughey"}, {"name": "Anne Hathaway"}, {"name": "Jessica Chastain"}]),
            "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
        },
        {
            "movie_id": 155,
            "title": "The Dark Knight",
            "cast": json.dumps([{"name": "Christian Bale"}, {"name": "Heath Ledger"}, {"name": "Aaron Eckhart"}]),
            "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
        },
        {
            "movie_id": 603,
            "title": "The Matrix",
            "cast": json.dumps([{"name": "Keanu Reeves"}, {"name": "Laurence Fishburne"}, {"name": "Carrie-Anne Moss"}]),
            "crew": json.dumps([{"job": "Director", "name": "Lana Wachowski"}]),
        },
        {
            "movie_id": 862,
            "title": "Toy Story",
            "cast": json.dumps([{"name": "Tom Hanks"}, {"name": "Tim Allen"}]),
            "crew": json.dumps([{"job": "Director", "name": "John Lasseter"}]),
        },
        {
            "movie_id": 863,
            "title": "Toy Story 2",
            "cast": json.dumps([{"name": "Tom Hanks"}, {"name": "Tim Allen"}]),
            "crew": json.dumps([{"job": "Director", "name": "John Lasseter"}]),
        },
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def processed_sample_df(sample_raw_movies_df, sample_raw_credits_df) -> pd.DataFrame:
    return preprocess_tmdb_dataframes(sample_raw_movies_df, sample_raw_credits_df)


@pytest.fixture()
def client(processed_sample_df, monkeypatch):
    """Provide a FastAPI TestClient wired to an isolated in-memory SQLite DB."""
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    with TestingSessionLocal() as db:
        seed_movies_into_db(db, processed_sample_df)
        fit_recommender_from_db(db, recommender)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    # Disable external TMDB HTTP calls and global DB bootstrap during automated tests
    import backend.main as main_module

    monkeypatch.setattr(tmdb_service, "enrich_movie", lambda movie, db: None)
    monkeypatch.setattr(tmdb_service, "enrich_movies", lambda movies, db, max_fetch=12: None)
    monkeypatch.setattr(main_module, "init_db", lambda: None)
    monkeypatch.setattr(main_module, "bootstrap_application", lambda db, model: None)
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)

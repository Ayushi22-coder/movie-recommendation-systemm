"""FastAPI application entrypoint for CineMatch Movie Recommendation System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select

from backend.config import settings
from backend.database import SessionLocal, init_db
from backend.ml.recommender import recommender
from backend.models import Movie
from backend.routers import movies, ratings, recommendations, watchlist
from backend.schemas import HealthResponse
from backend.services.data_loader import bootstrap_application
from backend.services.tmdb_service import tmdb_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema, seed movies if empty, and fit TF-IDF model."""
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    init_db()
    with SessionLocal() as db:
        bootstrap_application(db, recommender)
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "End-to-end ML-powered Movie Recommendation REST API built with FastAPI, "
        "SQLAlchemy (SQLite/PostgreSQL), Scikit-learn (TF-IDF + Cosine Similarity), "
        "and TMDB API integration."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(movies.router)
app.include_router(recommendations.router)
app.include_router(watchlist.router)
app.include_router(ratings.router)


@app.get("/", tags=["System"], summary="API Welcome")
def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"], summary="Health check")
def health_check() -> HealthResponse:
    db_ok = False
    movies_loaded = 0
    try:
        with SessionLocal() as db:
            movies_loaded = db.scalar(select(func.count(Movie.id))) or 0
            db_ok = True
    except Exception as exc:
        logger.error("Health check DB failure: %s", exc)

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=settings.app_version,
        database_connected=db_ok,
        movies_loaded=movies_loaded,
        model_ready=recommender.is_ready,
        tmdb_api_configured=tmdb_service.is_configured,
    )

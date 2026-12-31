"""ML-powered content-based movie recommendation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.ml.recommender import recommender
from backend.models import Movie
from backend.routers.serializers import serialize_movie_summary
from backend.schemas import RecommendationResponse, RecommendedMovie
from backend.services.tmdb_service import tmdb_service

router = APIRouter(prefix="/recommendations", tags=["Recommendations"])


def _build_recommendation_response(
    source_id: int,
    recs,
    db: Session,
) -> RecommendationResponse:
    source_movie = db.get(Movie, source_id)
    if not source_movie:
        raise HTTPException(status_code=404, detail=f"Source movie {source_id} not found.")

    rec_ids = [r.movie_id for r in recs]
    score_map = {r.movie_id: r.similarity_score for r in recs}

    movie_rows = db.scalars(select(Movie).where(Movie.id.in_(rec_ids))).all() if rec_ids else []
    movie_map = {m.id: m for m in movie_rows}
    ordered_movies = [movie_map[mid] for mid in rec_ids if mid in movie_map]

    tmdb_service.enrich_movie(source_movie, db)
    tmdb_service.enrich_movies(ordered_movies, db, max_fetch=len(ordered_movies))

    recommended_payload = [
        RecommendedMovie(
            **serialize_movie_summary(movie).model_dump(),
            similarity_score=score_map[movie.id],
        )
        for movie in ordered_movies
    ]

    return RecommendationResponse(
        source_movie=serialize_movie_summary(source_movie),
        recommendations=recommended_payload,
    )


@router.get(
    "/by-title/{title}",
    response_model=RecommendationResponse,
    summary="Recommend similar movies by title",
)
def recommend_by_title(
    title: str,
    top_n: int = Query(default=10, ge=1, le=25),
    db: Session = Depends(get_db),
) -> RecommendationResponse:
    if not recommender.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Recommendation model is not ready. Ensure dataset is loaded.",
        )

    try:
        source_id, recs = recommender.recommend_by_title(title, top_n=top_n)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return _build_recommendation_response(source_id, recs, db)


@router.get(
    "/{movie_id}",
    response_model=RecommendationResponse,
    summary="Recommend similar movies by TMDB movie ID",
)
def recommend_by_id(
    movie_id: int,
    top_n: int = Query(default=10, ge=1, le=25),
    db: Session = Depends(get_db),
) -> RecommendationResponse:
    if not recommender.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Recommendation model is not ready. Ensure dataset is loaded.",
        )

    try:
        recs = recommender.recommend_by_id(movie_id, top_n=top_n)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return _build_recommendation_response(movie_id, recs, db)

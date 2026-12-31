"""Shared ORM-to-Pydantic serialization helpers for API routers."""

from __future__ import annotations

from backend.models import Movie
from backend.schemas import MovieDetail, MovieSummary, split_pipe


def serialize_movie_summary(movie: Movie) -> MovieSummary:
    return MovieSummary(
        id=movie.id,
        title=movie.title,
        overview=movie.overview or "",
        genres=split_pipe(movie.genres),
        release_date=movie.release_date,
        release_year=movie.release_year,
        vote_average=movie.vote_average,
        vote_count=movie.vote_count,
        popularity=movie.popularity,
        runtime=movie.runtime,
        poster_url=movie.poster_url,
        director=movie.director or "",
    )


def serialize_movie_detail(
    movie: Movie,
    *,
    user_rating: float | None = None,
    user_review: str | None = None,
    in_watchlist: bool = False,
    community_avg_rating: float | None = None,
    community_rating_count: int = 0,
) -> MovieDetail:
    return MovieDetail(
        id=movie.id,
        title=movie.title,
        overview=movie.overview or "",
        genres=split_pipe(movie.genres),
        keywords=split_pipe(movie.keywords),
        cast=split_pipe(movie.cast),
        director=movie.director or "",
        tagline=movie.tagline or "",
        release_date=movie.release_date,
        release_year=movie.release_year,
        runtime=movie.runtime,
        vote_average=movie.vote_average,
        vote_count=movie.vote_count,
        popularity=movie.popularity,
        original_language=movie.original_language,
        budget=movie.budget,
        revenue=movie.revenue,
        poster_url=movie.poster_url,
        backdrop_url=movie.backdrop_url,
        user_rating=user_rating,
        user_review=user_review,
        in_watchlist=in_watchlist,
        community_avg_rating=community_avg_rating,
        community_rating_count=community_rating_count,
    )

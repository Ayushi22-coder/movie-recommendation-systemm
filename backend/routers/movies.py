"""Movie catalog, search, genres, and dashboard statistics endpoints."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Movie, UserRating, WatchlistItem
from backend.routers.serializers import serialize_movie_detail, serialize_movie_summary
from backend.schemas import (
    DashboardStats,
    GenreCount,
    MovieDetail,
    MovieListResponse,
    MovieSummary,
    split_pipe,
)
from backend.services.tmdb_service import tmdb_service

router = APIRouter(prefix="/movies", tags=["Movies"])


@router.get("", response_model=MovieListResponse, summary="List movies with pagination and filters")
def list_movies(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    genre: str | None = Query(default=None, description="Filter by genre name"),
    year: int | None = Query(default=None, ge=1900, le=2100),
    min_rating: float | None = Query(default=None, ge=0.0, le=10.0),
    sort_by: str = Query(
        default="popularity",
        pattern="^(popularity|vote_average|release_year|title)$",
    ),
    order: str = Query(default="desc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db),
) -> MovieListResponse:
    stmt = select(Movie)
    count_stmt = select(func.count(Movie.id))

    if genre:
        pattern = f"%{genre.strip()}%"
        stmt = stmt.where(Movie.genres.ilike(pattern))
        count_stmt = count_stmt.where(Movie.genres.ilike(pattern))
    if year is not None:
        stmt = stmt.where(Movie.release_year == year)
        count_stmt = count_stmt.where(Movie.release_year == year)
    if min_rating is not None:
        stmt = stmt.where(Movie.vote_average >= min_rating)
        count_stmt = count_stmt.where(Movie.vote_average >= min_rating)

    sort_column = {
        "popularity": Movie.popularity,
        "vote_average": Movie.vote_average,
        "release_year": Movie.release_year,
        "title": Movie.title,
    }[sort_by]
    order_fn = desc if order == "desc" else asc

    total = db.scalar(count_stmt) or 0
    movies = (
        db.scalars(
            stmt.order_by(order_fn(sort_column), asc(Movie.title))
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        .all()
    )

    tmdb_service.enrich_movies(list(movies), db, max_fetch=12)

    return MovieListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[serialize_movie_summary(m) for m in movies],
    )


@router.get("/titles", summary="Get lightweight list of all movie titles for autocomplete")
def list_movie_titles(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.execute(
        select(Movie.id, Movie.title, Movie.release_year).order_by(asc(Movie.title))
    ).all()
    return [
        {"id": r.id, "title": r.title, "release_year": r.release_year}
        for r in rows
    ]


@router.get("/search", response_model=list[MovieSummary], summary="Search movies by title (with fuzzy typo fallback)")
def search_movies(
    q: str = Query(..., min_length=1, max_length=200, description="Search query"),
    limit: int = Query(default=15, ge=1, le=50),
    db: Session = Depends(get_db),
) -> list[MovieSummary]:
    query = q.strip()
    if not query:
        return []

    movies = (
        db.scalars(
            select(Movie)
            .where(Movie.title.ilike(f"%{query}%"))
            .order_by(desc(Movie.popularity))
            .limit(limit)
        )
        .all()
    )

    # Prioritize exact and prefix matches while keeping popularity order inside each group
    lower_q = query.lower()
    ranked = sorted(
        movies,
        key=lambda m: (
            0 if m.title.lower() == lower_q else (1 if m.title.lower().startswith(lower_q) else 2),
            -m.popularity,
        ),
    )

    # Fuzzy fallback when substring search returns no matches (e.g. "the dark night" -> "The Dark Knight")
    if not ranked:
        all_candidates = db.execute(
            select(Movie.id, Movie.title, Movie.popularity)
        ).all()
        scored: list[tuple[float, float, int]] = []
        for mid, title, pop in all_candidates:
            lower_title = title.lower()
            ratio = SequenceMatcher(None, lower_q, lower_title).ratio()
            # Boost token overlap so partial fuzzy titles still rank high
            q_words = set(lower_q.split())
            t_words = set(lower_title.split())
            if q_words and t_words:
                word_hits = sum(
                    1
                    for qw in q_words
                    if any(SequenceMatcher(None, qw, tw).ratio() >= 0.78 for tw in t_words)
                )
                ratio = max(ratio, (word_hits / len(q_words)) * 0.85)
            if ratio >= 0.55:
                scored.append((ratio, float(pop or 0.0), mid))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_ids = [mid for _, _, mid in scored[:limit]]
        if top_ids:
            fuzzy_movies = db.scalars(select(Movie).where(Movie.id.in_(top_ids))).all()
            movie_map = {m.id: m for m in fuzzy_movies}
            ranked = [movie_map[mid] for mid in top_ids if mid in movie_map]

    tmdb_service.enrich_movies(ranked, db, max_fetch=10)
    return [serialize_movie_summary(m) for m in ranked]


@router.get("/genres", response_model=list[GenreCount], summary="Get all available movie genres")
def list_genres(db: Session = Depends(get_db)) -> list[GenreCount]:
    genre_rows = db.scalars(select(Movie.genres)).all()
    counter: Counter[str] = Counter()
    for raw in genre_rows:
        for genre in split_pipe(raw):
            counter[genre] += 1
    return [
        GenreCount(genre=name, count=count)
        for name, count in counter.most_common()
    ]


@router.get("/trending", response_model=list[MovieSummary], summary="Get top popular movies")
def trending_movies(
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> list[MovieSummary]:
    movies = (
        db.scalars(
            select(Movie).order_by(desc(Movie.popularity)).limit(limit)
        )
        .all()
    )
    tmdb_service.enrich_movies(list(movies), db, max_fetch=10)
    return [serialize_movie_summary(m) for m in movies]


@router.get("/top-rated", response_model=list[MovieSummary], summary="Get highest rated movies")
def top_rated_movies(
    limit: int = Query(default=10, ge=1, le=50),
    min_votes: int = Query(default=200, ge=0),
    db: Session = Depends(get_db),
) -> list[MovieSummary]:
    movies = (
        db.scalars(
            select(Movie)
            .where(Movie.vote_count >= min_votes)
            .order_by(desc(Movie.vote_average), desc(Movie.vote_count))
            .limit(limit)
        )
        .all()
    )
    if not movies:
        movies = (
            db.scalars(
                select(Movie)
                .order_by(desc(Movie.vote_average), desc(Movie.vote_count))
                .limit(limit)
            )
            .all()
        )
    tmdb_service.enrich_movies(list(movies), db, max_fetch=10)
    return [serialize_movie_summary(m) for m in movies]


@router.get("/stats", response_model=DashboardStats, summary="Get discovery dashboard statistics")
def dashboard_stats(
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> DashboardStats:
    total_movies = db.scalar(select(func.count(Movie.id))) or 0
    avg_rating = db.scalar(select(func.avg(Movie.vote_average))) or 0.0
    year_min = db.scalar(select(func.min(Movie.release_year)))
    year_max = db.scalar(select(func.max(Movie.release_year)))

    watchlist_count = (
        db.scalar(
            select(func.count(WatchlistItem.id)).where(WatchlistItem.user_id == user_id)
        )
        or 0
    )
    ratings_count = (
        db.scalar(
            select(func.count(UserRating.id)).where(UserRating.user_id == user_id)
        )
        or 0
    )

    genre_rows = db.scalars(select(Movie.genres)).all()
    counter: Counter[str] = Counter()
    for raw in genre_rows:
        for genre in split_pipe(raw):
            counter[genre] += 1

    return DashboardStats(
        total_movies=total_movies,
        total_genres=len(counter),
        avg_rating=round(float(avg_rating), 2),
        total_watchlist_items=watchlist_count,
        total_user_ratings=ratings_count,
        year_min=year_min,
        year_max=year_max,
        top_genres=[
            GenreCount(genre=name, count=count)
            for name, count in counter.most_common(12)
        ],
    )


@router.get("/{movie_id}", response_model=MovieDetail, summary="Get full movie details")
def get_movie(
    movie_id: int,
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> MovieDetail:
    movie = db.get(Movie, movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie with id {movie_id} not found.")

    tmdb_service.enrich_movie(movie, db)

    user_rating_row = db.scalar(
        select(UserRating).where(
            UserRating.movie_id == movie_id, UserRating.user_id == user_id
        )
    )
    in_watchlist = (
        db.scalar(
            select(WatchlistItem.id).where(
                WatchlistItem.movie_id == movie_id, WatchlistItem.user_id == user_id
            )
        )
        is not None
    )

    community_row = db.execute(
        select(func.avg(UserRating.rating), func.count(UserRating.id)).where(
            UserRating.movie_id == movie_id
        )
    ).one()
    community_avg = round(float(community_row[0]), 2) if community_row[0] is not None else None
    community_count = int(community_row[1] or 0)

    return serialize_movie_detail(
        movie,
        user_rating=user_rating_row.rating if user_rating_row else None,
        user_review=user_rating_row.review if user_rating_row else None,
        in_watchlist=in_watchlist,
        community_avg_rating=community_avg,
        community_rating_count=community_count,
    )

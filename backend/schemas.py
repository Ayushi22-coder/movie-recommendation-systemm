"""Pydantic v2 request and response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


def split_pipe(value: str | None) -> list[str]:
    """Convert a pipe-delimited database string into a clean list."""
    if not value:
        return []
    return [item.strip() for item in value.split("|") if item.strip()]


class MovieSummary(BaseModel):
    """Compact movie card representation used in lists and search results."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    overview: str = ""
    genres: list[str] = Field(default_factory=list)
    release_date: str | None = None
    release_year: int | None = None
    vote_average: float = 0.0
    vote_count: int = 0
    popularity: float = 0.0
    runtime: float | None = None
    poster_url: str | None = None
    director: str = ""


class MovieDetail(MovieSummary):
    """Full movie details returned on single-movie lookup."""

    keywords: list[str] = Field(default_factory=list)
    cast: list[str] = Field(default_factory=list)
    tagline: str = ""
    original_language: str = "en"
    budget: float = 0.0
    revenue: float = 0.0
    backdrop_url: str | None = None
    user_rating: float | None = None
    user_review: str | None = None
    in_watchlist: bool = False
    community_avg_rating: float | None = None
    community_rating_count: int = 0


class RecommendedMovie(MovieSummary):
    """Recommended movie paired with its cosine similarity score."""

    similarity_score: float = Field(..., ge=0.0, le=1.0)


class RecommendationResponse(BaseModel):
    """Response payload for ML similarity recommendations."""

    source_movie: MovieSummary
    algorithm: str = "TF-IDF + Cosine Similarity (Content-Based Filtering)"
    recommendations: list[RecommendedMovie]


class MovieListResponse(BaseModel):
    """Paginated movie listing payload."""

    total: int
    page: int
    page_size: int
    items: list[MovieSummary]


class GenreCount(BaseModel):
    genre: str
    count: int


class DashboardStats(BaseModel):
    """Aggregate metrics for the discovery dashboard."""

    total_movies: int
    total_genres: int
    avg_rating: float
    total_watchlist_items: int
    total_user_ratings: int
    year_min: int | None = None
    year_max: int | None = None
    top_genres: list[GenreCount]


class WatchlistCreate(BaseModel):
    movie_id: int = Field(..., gt=0)
    user_id: str = Field(default="default_user", min_length=1, max_length=100)


class WatchlistItemResponse(BaseModel):
    id: int
    user_id: str
    movie_id: int
    added_at: datetime
    movie: MovieSummary


class WatchlistResponse(BaseModel):
    user_id: str
    total: int
    items: list[WatchlistItemResponse]


class RatingCreate(BaseModel):
    movie_id: int = Field(..., gt=0)
    user_id: str = Field(default="default_user", min_length=1, max_length=100)
    rating: float = Field(..., ge=1.0, le=5.0)
    review: str | None = Field(default=None, max_length=1000)


class RatingResponse(BaseModel):
    id: int
    user_id: str
    movie_id: int
    rating: float
    review: str | None = None
    created_at: datetime
    updated_at: datetime
    movie: MovieSummary


class RatingsListResponse(BaseModel):
    user_id: str
    total: int
    average_rating: float | None = None
    items: list[RatingResponse]


class MessageResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    database_connected: bool
    movies_loaded: int
    model_ready: bool
    tmdb_api_configured: bool

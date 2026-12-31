"""SQLAlchemy ORM models for movies, watchlist items, and user ratings."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Movie(Base):
    """Cleaned movie metadata loaded from the TMDB 5000 dataset."""

    __tablename__ = "movies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)  # TMDB movie ID
    title: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
    overview: Mapped[str] = mapped_column(Text, default="", nullable=False)
    genres: Mapped[str] = mapped_column(String(500), default="", nullable=False)  # pipe-separated
    keywords: Mapped[str] = mapped_column(Text, default="", nullable=False)  # pipe-separated
    cast: Mapped[str] = mapped_column(String(500), default="", nullable=False)  # pipe-separated top 5
    director: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    tagline: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    release_date: Mapped[str | None] = mapped_column(String(20), nullable=True, index=True)
    release_year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    runtime: Mapped[float | None] = mapped_column(Float, nullable=True)
    vote_average: Mapped[float] = mapped_column(Float, default=0.0, nullable=False, index=True)
    vote_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    popularity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False, index=True)
    original_language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    budget: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    revenue: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    poster_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    backdrop_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    tags: Mapped[str] = mapped_column(Text, default="", nullable=False)  # combined ML feature text

    watchlist_entries: Mapped[list["WatchlistItem"]] = relationship(
        back_populates="movie", cascade="all, delete-orphan"
    )
    ratings: Mapped[list["UserRating"]] = relationship(
        back_populates="movie", cascade="all, delete-orphan"
    )


class WatchlistItem(Base):
    """Movie saved to a user's personal watchlist."""

    __tablename__ = "watchlist"
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", name="uq_watchlist_user_movie"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(100), default="default_user", index=True, nullable=False)
    movie_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True
    )
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    movie: Mapped[Movie] = relationship(back_populates="watchlist_entries")


class UserRating(Base):
    """User rating (1.0 - 5.0 stars) and optional review for a movie."""

    __tablename__ = "user_ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", name="uq_rating_user_movie"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(100), default="default_user", index=True, nullable=False)
    movie_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rating: Mapped[float] = mapped_column(Float, nullable=False)
    review: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    movie: Mapped[Movie] = relationship(back_populates="ratings")

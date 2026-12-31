"""TMDB API client for fetching and caching movie posters & backdrops.

Falls back gracefully when `TMDB_API_KEY` is not configured or the external
API is unreachable so the application remains fully functional offline.
"""

from __future__ import annotations

import logging
import threading

import requests
from sqlalchemy.orm import Session

from backend.config import settings
from backend.models import Movie

logger = logging.getLogger(__name__)


class TMDBService:
    """Thin caching client for The Movie Database (TMDB) v3 API."""

    def __init__(self, timeout: float = 4.0) -> None:
        self.timeout = timeout
        self._cache: dict[int, tuple[str | None, str | None]] = {}
        self._lock = threading.RLock()

    @property
    def is_configured(self) -> bool:
        return settings.has_tmdb_key

    def fetch_movie_images(self, movie_id: int) -> tuple[str | None, str | None]:
        """Return `(poster_url, backdrop_url)` for a TMDB movie ID."""
        if not self.is_configured:
            return None, None

        with self._lock:
            if movie_id in self._cache:
                return self._cache[movie_id]

        url = f"{settings.tmdb_base_url}/movie/{movie_id}"
        try:
            response = requests.get(
                url,
                params={"api_key": settings.tmdb_api_key},
                timeout=self.timeout,
            )
            if response.status_code != 200:
                result = (None, None)
            else:
                payload = response.json()
                poster_path = payload.get("poster_path")
                backdrop_path = payload.get("backdrop_path")
                poster_url = f"{settings.tmdb_image_base_url}{poster_path}" if poster_path else None
                backdrop_url = (
                    f"https://image.tmdb.org/t/p/w1280{backdrop_path}" if backdrop_path else None
                )
                result = (poster_url, backdrop_url)
        except requests.RequestException as exc:
            logger.debug("TMDB lookup failed for movie %s: %s", movie_id, exc)
            result = (None, None)

        with self._lock:
            self._cache[movie_id] = result
        return result

    def enrich_movie(self, movie: Movie, db: Session) -> None:
        """Populate missing poster/backdrop URLs on a Movie ORM record and persist."""
        if movie.poster_url or not self.is_configured:
            return

        poster_url, backdrop_url = self.fetch_movie_images(movie.id)
        if poster_url or backdrop_url:
            movie.poster_url = poster_url
            movie.backdrop_url = backdrop_url
            db.add(movie)
            try:
                db.commit()
            except Exception:
                db.rollback()

    def enrich_movies(self, movies: list[Movie], db: Session, max_fetch: int = 12) -> None:
        """Enrich up to `max_fetch` movies lacking posters in a single request."""
        if not self.is_configured:
            return

        updated = False
        fetched = 0
        for movie in movies:
            if movie.poster_url:
                continue
            if fetched >= max_fetch:
                break
            poster_url, backdrop_url = self.fetch_movie_images(movie.id)
            fetched += 1
            if poster_url or backdrop_url:
                movie.poster_url = poster_url
                movie.backdrop_url = backdrop_url
                db.add(movie)
                updated = True

        if updated:
            try:
                db.commit()
            except Exception:
                db.rollback()


tmdb_service = TMDBService()

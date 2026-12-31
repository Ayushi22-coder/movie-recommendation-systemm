"""HTTP client wrapping the CineMatch FastAPI backend REST API."""

from __future__ import annotations

import os
from typing import Any

import requests


def get_default_api_url() -> str:
    """Resolve backend API URL from Streamlit secrets, env var, or localhost."""
    try:
        import streamlit as st

        secret_url = st.secrets.get("BACKEND_API_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        pass
    return os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


class MovieAPIClient:
    """Typed client for all CineMatch REST endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0) -> None:
        self.base_url = (base_url or get_default_api_url()).rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method, url, params=params, json=json, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise BackendAPIError(
                f"Cannot reach backend API at {self.base_url}. "
                f"Start it with `uvicorn backend.main:app --reload`."
            ) from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BackendAPIError(f"API error ({response.status_code}): {detail}")

        return response.json()

    # System
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    # Movies
    def list_movies(
        self,
        *,
        page: int = 1,
        page_size: int = 12,
        genre: str | None = None,
        year: int | None = None,
        min_rating: float | None = None,
        sort_by: str = "popularity",
        order: str = "desc",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "page": page,
            "page_size": page_size,
            "sort_by": sort_by,
            "order": order,
        }
        if genre and genre != "All":
            params["genre"] = genre
        if year:
            params["year"] = year
        if min_rating is not None and min_rating > 0:
            params["min_rating"] = min_rating
        return self._request("GET", "/movies", params=params)

    def get_movie_titles(self) -> list[dict[str, Any]]:
        return self._request("GET", "/movies/titles")

    def search_movies(self, query: str, limit: int = 15) -> list[dict[str, Any]]:
        return self._request("GET", "/movies/search", params={"q": query, "limit": limit})

    def get_movie(self, movie_id: int, user_id: str) -> dict[str, Any]:
        return self._request("GET", f"/movies/{movie_id}", params={"user_id": user_id})

    def get_genres(self) -> list[dict[str, Any]]:
        return self._request("GET", "/movies/genres")

    def get_trending(self, limit: int = 10) -> list[dict[str, Any]]:
        return self._request("GET", "/movies/trending", params={"limit": limit})

    def get_top_rated(self, limit: int = 10) -> list[dict[str, Any]]:
        return self._request("GET", "/movies/top-rated", params={"limit": limit})

    def get_stats(self, user_id: str) -> dict[str, Any]:
        return self._request("GET", "/movies/stats", params={"user_id": user_id})

    # Recommendations
    def get_recommendations(self, movie_id: int, top_n: int = 10) -> dict[str, Any]:
        return self._request(
            "GET", f"/recommendations/{movie_id}", params={"top_n": top_n}
        )

    def get_recommendations_by_title(self, title: str, top_n: int = 10) -> dict[str, Any]:
        return self._request(
            "GET", f"/recommendations/by-title/{title}", params={"top_n": top_n}
        )

    # Watchlist
    def get_watchlist(self, user_id: str) -> dict[str, Any]:
        return self._request("GET", "/watchlist", params={"user_id": user_id})

    def add_to_watchlist(self, movie_id: int, user_id: str) -> dict[str, Any]:
        return self._request(
            "POST", "/watchlist", json={"movie_id": movie_id, "user_id": user_id}
        )

    def remove_from_watchlist(self, movie_id: int, user_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE", f"/watchlist/{movie_id}", params={"user_id": user_id}
        )

    # Ratings
    def submit_rating(
        self,
        movie_id: int,
        user_id: str,
        rating: float,
        review: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/ratings",
            json={
                "movie_id": movie_id,
                "user_id": user_id,
                "rating": rating,
                "review": review,
            },
        )

    def get_ratings(self, user_id: str) -> dict[str, Any]:
        return self._request("GET", "/ratings", params={"user_id": user_id})

    def delete_rating(self, movie_id: int, user_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE", f"/ratings/{movie_id}", params={"user_id": user_id}
        )

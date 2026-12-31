"""Integration tests for all CineMatch FastAPI REST endpoints."""

from __future__ import annotations


def test_root_and_health(client):
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["docs"] == "/docs"

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    data = health_resp.json()
    assert data["model_ready"] is True


def test_list_search_genres_and_stats(client):
    list_resp = client.get("/movies", params={"page": 1, "page_size": 3, "sort_by": "vote_average"})
    assert list_resp.status_code == 200
    payload = list_resp.json()
    assert payload["total"] == 6
    assert len(payload["items"]) == 3
    assert payload["items"][0]["title"] == "The Dark Knight"

    genre_filter = client.get("/movies", params={"genre": "Animation"})
    assert genre_filter.status_code == 200
    assert genre_filter.json()["total"] == 2

    search_resp = client.get("/movies/search", params={"q": "Toy"})
    assert search_resp.status_code == 200
    titles = [m["title"] for m in search_resp.json()]
    assert "Toy Story" in titles and "Toy Story 2" in titles

    # Fuzzy typo search fallback ("the dark night" -> "The Dark Knight")
    fuzzy_resp = client.get("/movies/search", params={"q": "the dark night"})
    assert fuzzy_resp.status_code == 200
    assert any(m["title"] == "The Dark Knight" for m in fuzzy_resp.json())

    # Autocomplete titles endpoint
    titles_resp = client.get("/movies/titles")
    assert titles_resp.status_code == 200
    assert len(titles_resp.json()) == 6

    genres_resp = client.get("/movies/genres")
    assert genres_resp.status_code == 200
    assert any(g["genre"] == "Science Fiction" for g in genres_resp.json())

    stats_resp = client.get("/movies/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["total_movies"] == 6


def test_recommendations_endpoints(client):
    rec_by_id = client.get("/recommendations/862", params={"top_n": 3})
    assert rec_by_id.status_code == 200
    data = rec_by_id.json()
    assert data["source_movie"]["title"] == "Toy Story"
    assert len(data["recommendations"]) == 3
    assert data["recommendations"][0]["title"] == "Toy Story 2"

    rec_by_title = client.get("/recommendations/by-title/Inception", params={"top_n": 3})
    assert rec_by_title.status_code == 200
    assert rec_by_title.json()["source_movie"]["id"] == 27205

    missing = client.get("/recommendations/9999999")
    assert missing.status_code == 404


def test_watchlist_crud(client):
    user = "pytest_user"
    # Empty initially
    resp = client.get("/watchlist", params={"user_id": user})
    assert resp.status_code == 200
    assert resp.json()["total"] == 0

    # Add movie
    add_resp = client.post("/watchlist", json={"movie_id": 27205, "user_id": user})
    assert add_resp.status_code == 201
    assert add_resp.json()["movie"]["title"] == "Inception"

    # Idempotent re-add
    dup_resp = client.post("/watchlist", json={"movie_id": 27205, "user_id": user})
    assert dup_resp.status_code == 201

    # Retrieve watchlist
    list_resp = client.get("/watchlist", params={"user_id": user})
    assert list_resp.json()["total"] == 1

    # Detail reflects watchlist status
    detail = client.get("/movies/27205", params={"user_id": user})
    assert detail.json()["in_watchlist"] is True

    # Remove movie
    del_resp = client.delete("/watchlist/27205", params={"user_id": user})
    assert del_resp.status_code == 200

    # Second delete returns 404
    del_missing = client.delete("/watchlist/27205", params={"user_id": user})
    assert del_missing.status_code == 404


def test_ratings_crud(client):
    user = "rater_user"
    # Create rating
    create_resp = client.post(
        "/ratings",
        json={
            "movie_id": 157336,
            "user_id": user,
            "rating": 4.5,
            "review": "Breathtaking visuals and score.",
        },
    )
    assert create_resp.status_code == 201
    assert create_resp.json()["rating"] == 4.5

    # Update rating
    upd_resp = client.post(
        "/ratings",
        json={
            "movie_id": 157336,
            "user_id": user,
            "rating": 5.0,
            "review": "Masterpiece!",
        },
    )
    assert upd_resp.status_code == 201
    assert upd_resp.json()["rating"] == 5.0

    # List ratings
    list_resp = client.get("/ratings", params={"user_id": user})
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["average_rating"] == 5.0

    # Movie detail reflects user and community rating
    detail = client.get("/movies/157336", params={"user_id": user})
    assert detail.json()["user_rating"] == 5.0
    assert detail.json()["community_avg_rating"] == 5.0
    assert detail.json()["community_rating_count"] == 1

    # Validation error for out-of-range rating
    bad_resp = client.post("/ratings", json={"movie_id": 157336, "user_id": user, "rating": 9.0})
    assert bad_resp.status_code == 422

    # Delete rating
    del_resp = client.delete("/ratings/157336", params={"user_id": user})
    assert del_resp.status_code == 200
    assert client.get("/ratings/157336", params={"user_id": user}).status_code == 404

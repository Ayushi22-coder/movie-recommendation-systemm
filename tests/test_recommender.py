"""Unit tests for the TF-IDF + Cosine Similarity recommender."""

from __future__ import annotations

import pytest
from sklearn.metrics.pairwise import cosine_similarity

from backend.ml.recommender import ContentBasedRecommender


def test_recommend_by_id_returns_similar_movies(processed_sample_df):
    rec = ContentBasedRecommender(max_features=2000)
    rec.fit(processed_sample_df)

    # Toy Story should strongly match Toy Story 2 as its #1 recommendation
    results = rec.recommend_by_id(862, top_n=3)
    assert len(results) == 3
    assert results[0].movie_id == 863
    assert results[0].title == "Toy Story 2"
    assert all(r.movie_id != 862 for r in results)
    assert all(0.0 <= r.similarity_score <= 1.0 for r in results)


def test_recommend_by_title_substring_match(processed_sample_df):
    rec = ContentBasedRecommender(max_features=2000)
    rec.fit(processed_sample_df)

    source_id, results = rec.recommend_by_title("inception", top_n=3)
    assert source_id == 27205
    assert len(results) == 3
    top_titles = {r.title for r in results}
    assert "The Matrix" in top_titles or "Interstellar" in top_titles


def test_similarity_matches_sklearn_cosine_similarity(processed_sample_df):
    rec = ContentBasedRecommender(max_features=2000)
    rec.fit(processed_sample_df)

    expected = float(cosine_similarity(rec.tfidf_matrix[0], rec.tfidf_matrix[1])[0, 0])
    actual = rec.similarity_between(
        int(processed_sample_df.iloc[0]["id"]),
        int(processed_sample_df.iloc[1]["id"]),
    )
    assert pytest.approx(round(expected, 4), abs=1e-4) == actual


def test_unknown_movie_raises_key_error(processed_sample_df):
    rec = ContentBasedRecommender(max_features=2000)
    rec.fit(processed_sample_df)

    with pytest.raises(KeyError):
        rec.recommend_by_id(9999999)
    with pytest.raises(KeyError):
        rec.recommend_by_title("Nonexistent Movie Title XYZ")

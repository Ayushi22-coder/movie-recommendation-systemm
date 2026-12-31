"""Content-Based Movie Recommender powered by TF-IDF & Cosine Similarity.

Why on-demand `linear_kernel` instead of storing a full N×N matrix?
- `TfidfVectorizer` outputs L2-normalized sparse vectors by default.
- For L2-normalized vectors, `linear_kernel(x, Y)` is mathematically identical
  to `cosine_similarity(x, Y)`.
- Computing similarity for one query movie row takes ~1-2 ms on 4,800 movies
  and keeps memory usage around ~5 MB (ideal for Render's free tier) instead
  of ~184 MB for a dense float64 matrix.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass(frozen=True)
class RecommendationResult:
    """Single recommended movie entry from the ML engine."""

    movie_id: int
    title: str
    similarity_score: float


class ContentBasedRecommender:
    """TF-IDF + Cosine Similarity content-based recommender."""

    def __init__(self, max_features: int = 8000, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._movie_ids: list[int] = []
        self._titles: list[str] = []
        self._id_to_idx: dict[int, int] = {}
        self._title_to_idx: dict[str, int] = {}
        self._lock = threading.RLock()

    @property
    def is_ready(self) -> bool:
        return self.tfidf_matrix is not None and len(self._movie_ids) > 0

    @property
    def movie_count(self) -> int:
        return len(self._movie_ids)

    def fit(self, df: pd.DataFrame) -> None:
        """Fit the TF-IDF vectorizer on processed movie metadata (`id`, `title`, `tags`)."""
        with self._lock:
            if df.empty:
                self.tfidf_matrix = None
                self._movie_ids = []
                self._titles = []
                self._id_to_idx = {}
                self._title_to_idx = {}
                return

            working = df.reset_index(drop=True)
            corpus = working["tags"].fillna("").astype(str).tolist()
            # Ensure movies with empty tags fall back to title/genres so every row is searchable
            for i, text in enumerate(corpus):
                if not text.strip():
                    corpus[i] = str(working.at[i, "title"]).lower()

            vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                stop_words="english",
                ngram_range=self.ngram_range,
                sublinear_tf=True,
                norm="l2",
            )
            tfidf_matrix = vectorizer.fit_transform(corpus)

            movie_ids = working["id"].astype(int).tolist()
            titles = working["title"].astype(str).tolist()

            self.vectorizer = vectorizer
            self.tfidf_matrix = tfidf_matrix
            self._movie_ids = movie_ids
            self._titles = titles
            self._id_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
            self._title_to_idx = {title.lower(): idx for idx, title in enumerate(titles)}

    def fit_from_records(self, records: list[dict]) -> None:
        """Convenience wrapper to fit directly from ORM/dict records."""
        df = pd.DataFrame(records)
        self.fit(df)

    def recommend_by_id(self, movie_id: int, top_n: int = 10) -> list[RecommendationResult]:
        """Return the top-N most similar movies for a given TMDB movie ID."""
        with self._lock:
            if not self.is_ready:
                raise RuntimeError("Recommender model has not been fitted yet.")
            if movie_id not in self._id_to_idx:
                raise KeyError(f"Movie ID {movie_id} not found in recommender index.")

            idx = self._id_to_idx[movie_id]
            return self._top_similar_for_index(idx, top_n=top_n)

    def recommend_by_title(self, title: str, top_n: int = 10) -> tuple[int, list[RecommendationResult]]:
        """Find a movie by exact or substring title match and return recommendations."""
        with self._lock:
            if not self.is_ready:
                raise RuntimeError("Recommender model has not been fitted yet.")

            query = title.strip().lower()
            if not query:
                raise KeyError("Movie title cannot be empty.")

            idx = self._title_to_idx.get(query)
            if idx is None:
                # Fallback to best substring match (shortest title containing query)
                matches = [
                    (i, t) for i, t in enumerate(self._titles) if query in t.lower()
                ]
                if not matches:
                    raise KeyError(f"No movie found matching title '{title}'.")
                matches.sort(key=lambda pair: len(pair[1]))
                idx = matches[0][0]

            return self._movie_ids[idx], self._top_similar_for_index(idx, top_n=top_n)

    def _top_similar_for_index(self, idx: int, top_n: int) -> list[RecommendationResult]:
        # Equivalent to cosine_similarity because TF-IDF vectors are L2-normalized.
        scores = linear_kernel(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        scores[idx] = -1.0  # exclude the movie itself

        limit = max(0, min(top_n, len(self._movie_ids) - 1))
        if limit == 0:
            return []

        top_indices = np.argpartition(scores, -limit)[-limit:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[RecommendationResult] = []
        for sim_idx in top_indices:
            score = float(np.clip(scores[sim_idx], 0.0, 1.0))
            results.append(
                RecommendationResult(
                    movie_id=self._movie_ids[sim_idx],
                    title=self._titles[sim_idx],
                    similarity_score=round(score, 4),
                )
            )
        return results

    def similarity_between(self, movie_id_a: int, movie_id_b: int) -> float:
        """Compute cosine similarity between two indexed movies."""
        with self._lock:
            idx_a = self._id_to_idx[movie_id_a]
            idx_b = self._id_to_idx[movie_id_b]
            score = float(linear_kernel(self.tfidf_matrix[idx_a], self.tfidf_matrix[idx_b])[0, 0])
            return round(float(np.clip(score, 0.0, 1.0)), 4)


# Singleton recommender shared across the FastAPI app lifespan
recommender = ContentBasedRecommender()

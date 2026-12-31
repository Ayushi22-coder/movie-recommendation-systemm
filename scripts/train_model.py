"""Offline preprocessing, database seeding, and recommender smoke-test script.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --force-db-update
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.database import SessionLocal, init_db
from backend.ml.preprocessing import preprocess_from_files
from backend.ml.recommender import ContentBasedRecommender
from backend.services.data_loader import seed_movies_into_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess TMDB data, seed DB, and train TF-IDF model.")
    parser.add_argument(
        "--force-db-update",
        action="store_true",
        help="Refresh all existing movie rows in the database.",
    )
    args = parser.parse_args()

    start = time.perf_counter()

    if settings.raw_movies_csv.exists():
        print(f"Preprocessing raw TMDB dataset: {settings.raw_movies_csv}")
        df = preprocess_from_files(
            movies_csv=settings.raw_movies_csv,
            credits_csv=settings.raw_credits_csv if settings.raw_credits_csv.exists() else None,
            output_csv=settings.processed_movies_csv,
        )
        print(f"Saved processed dataset ({len(df):,} movies) -> {settings.processed_movies_csv}")
    elif settings.processed_movies_csv.exists():
        import pandas as pd

        print(f"Loading existing processed dataset: {settings.processed_movies_csv}")
        df = pd.read_csv(settings.processed_movies_csv)
    else:
        print("Error: No dataset found.")
        print("Run `python scripts/download_dataset.py` first.")
        return 1

    init_db()
    with SessionLocal() as db:
        inserted = seed_movies_into_db(db, df, force_update=args.force_db_update)
        print(f"Database ready ({inserted:,} new movies inserted).")

    rec = ContentBasedRecommender(max_features=settings.tfidf_max_features)
    rec.fit(df)
    print(f"TF-IDF + Cosine Similarity model fitted on {rec.movie_count:,} movies.")

    # Quick sanity-check recommendation
    sample_title = "Inception" if "Inception" in df["title"].values else str(df.iloc[0]["title"])
    _, top_recs = rec.recommend_by_title(sample_title, top_n=5)
    print(f"\nSample recommendations for '{sample_title}':")
    for rank, item in enumerate(top_recs, start=1):
        print(f"  {rank}. {item.title} (similarity={item.similarity_score:.4f})")

    elapsed = time.perf_counter() - start
    print(f"\nDone in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

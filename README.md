# CineMatch — End-to-End Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20Cosine%20Similarity-F7931E?logo=scikitlearn&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-SQLite%20%7C%20PostgreSQL-D71F00)
![Tests](https://img.shields.io/badge/pytest-automated-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**CineMatch** is an end-to-end, full-stack Machine Learning web application that recommends similar movies using **Content-Based Filtering**, **TF-IDF Vectorization**, and **Cosine Similarity** on the **TMDB 5000 Movie Dataset** from Kaggle.

Users can search and explore thousands of movies, inspect detailed metadata and posters (via TMDB API with stylized fallback cards), get top-5/10/15 ML-powered recommendations with similarity scores, rate & review movies, and maintain a personal watchlist — backed by a documented **FastAPI REST API** and **SQLite / PostgreSQL** database.

---

## System Architecture

```mermaid
flowchart LR
    U["User Browser"] --> FE["Streamlit Frontend<br/>(Streamlit Community Cloud)"]
    FE -->|REST JSON| API["FastAPI Backend<br/>(Render)"]
    API --> ML["ML Engine<br/>TF-IDF + Cosine Similarity"]
    API --> DB[("SQLite (local)<br/>PostgreSQL (hosted)")]
    API --> TMDB["TMDB API<br/>(Posters & Backdrops)"]
    DATA["TMDB 5000 Dataset<br/>(Kaggle CSVs)"] --> PREP["Preprocessing Pipeline<br/>backend/ml/preprocessing.py"]
    PREP --> DB
    PREP --> ML
```

---

## Key Features

### User-Facing Features
- **Discovery Dashboard** — KPI metrics, interactive Plotly genre chart, Trending Now, Critically Acclaimed, and full catalog browser with genre, rating, sort, and pagination filters.
- **Movie Search & Details** — Fast title search (exact, prefix, and substring ranking), full movie details (overview, tagline, genres, top 5 cast, director, runtime, budget, revenue, TMDB & community ratings).
- **ML Recommendations** — Top-5, Top-10, or Top-15 similar movies ranked with **Cosine Similarity % match badges** and one-click exploration.
- **Personal Watchlist** — Save and remove movies per user profile.
- **User Ratings & Reviews** — Submit/update 1–5 star ratings with optional written reviews and view your personal rating distribution chart.
- **TMDB Posters + Smart Fallbacks** — Live HD posters when `TMDB_API_KEY` is configured (cached in DB to avoid rate limits), plus crisp genre-gradient poster cards when running offline.

### Backend REST API Features
- Interactive **Swagger UI** (`/docs`) and **ReDoc** (`/redoc`) documentation.
- Ready-to-import **Postman collection** (`postman/movie_recommender.postman_collection.json`).
- SQLite locally and automatic **PostgreSQL** support (`DATABASE_URL` normalization for Render).
- Memory-efficient on-demand `linear_kernel` similarity over L2-normalized TF-IDF vectors (~5 MB RAM instead of ~184 MB dense matrix, mathematically identical to `cosine_similarity`).

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (`TfidfVectorizer`, Cosine Similarity / `linear_kernel`) |
| Backend API | FastAPI, Uvicorn, Pydantic v2 |
| Database | SQLAlchemy 2.0, SQLite (local), PostgreSQL (Render) |
| Frontend | Streamlit, Plotly |
| External API | TMDB API v3 |
| API Testing | Swagger UI, Postman |
| Automated Testing | Pytest, FastAPI `TestClient` (HTTPX) |
| CI/CD & Hosting | GitHub Actions, Render (API + DB), Streamlit Community Cloud (UI) |

---

## Project Structure

```text
movie-recommendation-system/
├── backend/
│   ├── ml/
│   │   ├── preprocessing.py      # JSON parsing, cleaning, weighted tag engineering
│   │   └── recommender.py        # TF-IDF + Cosine Similarity recommender engine
│   ├── routers/
│   │   ├── movies.py             # Catalog, search, genres, trending, top-rated, stats
│   │   ├── recommendations.py    # /recommendations/{id} and /recommendations/by-title/{title}
│   │   ├── watchlist.py          # Watchlist CRUD API
│   │   ├── ratings.py            # Ratings & reviews CRUD API
│   │   └── serializers.py        # ORM -> Pydantic converters
│   ├── services/
│   │   ├── data_loader.py        # Idempotent CSV -> DB loader & model bootstrap
│   │   └── tmdb_service.py       # Caching TMDB API poster/backdrop client
│   ├── config.py                 # Env-driven settings + PostgreSQL URL normalization
│   ├── database.py               # SQLAlchemy engine & session dependency
│   ├── models.py                 # Movie, WatchlistItem, UserRating tables
│   ├── schemas.py                # Pydantic v2 schemas
│   └── main.py                   # FastAPI entrypoint with lifespan bootstrap
├── frontend/
│   ├── api_client.py             # Typed HTTP client for FastAPI backend
│   ├── styles.py                 # Dark cinema CSS theme & fallback poster generator
│   └── app.py                    # Multi-view Streamlit web application
├── scripts/
│   ├── download_dataset.py       # Download TMDB 5000 CSVs (mirror or Kaggle CLI)
│   ├── train_model.py            # Preprocess dataset, seed DB, smoke-test ML engine
│   └── run_local.ps1             # Convenience launcher for Windows
├── notebooks/
│   └── eda_and_modeling.ipynb    # Reproducible EDA & recommendation walkthrough
├── postman/
│   └── movie_recommender.postman_collection.json
├── tests/
│   ├── conftest.py               # Isolated in-memory SQLite + TestClient fixtures
│   ├── test_preprocessing.py     # Unit tests for preprocessing pipeline
│   ├── test_recommender.py       # Unit tests for TF-IDF + cosine similarity
│   └── test_api.py               # Integration tests for all REST endpoints
├── .github/workflows/ci.yml      # Automated pytest workflow
├── .streamlit/config.toml        # Streamlit dark cinema theme
├── render.yaml                   # Render Blueprint (API + PostgreSQL)
├── Procfile                      # Process file for PaaS hosting
├── requirements.txt              # Full local dev dependencies
├── requirements-backend.txt      # Lightweight backend deploy deps
├── requirements-frontend.txt     # Lightweight frontend deploy deps
└── .env.example                  # Environment variable template
```

---

## How the ML Recommendation Engine Works

1. **Load Dataset** — Loads `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from `data/raw/`.
2. **Clean & Parse Metadata** — Extracts structured fields from TMDB JSON columns: `genres`, top 15 `keywords`, top 5 `cast`, and `director` from `crew`.
3. **Feature Engineering (`tags`)** — Collapses spaces inside multi-word names (e.g., `Christopher Nolan` → `christophernolan`, `Science Fiction` → `sciencefiction`) so unrelated first names don't cause false matches, then combines `overview`, `tagline`, weighted `genres` (2×), `keywords`, `cast`, and weighted `director` (2×).
4. **TF-IDF Vectorization** — Fits `TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english", norm="l2")`.
5. **Cosine Similarity** — Computes exact cosine similarity scores between the selected movie and every other movie in the catalog.
6. **Rank & Return Top-N** — Excludes the query movie and returns the top 5, 10, or 15 most similar movies with normalized similarity scores in `[0, 1]`.

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service, DB, ML model, and TMDB config health check |
| `GET` | `/movies` | Paginated movie listing with `genre`, `year`, `min_rating`, `sort_by`, `order` |
| `GET` | `/movies/search?q=...` | Search movies by title (ranked exact → prefix → substring) |
| `GET` | `/movies/{movie_id}` | Full movie metadata, user rating, watchlist flag & community score |
| `GET` | `/movies/genres` | List all genres with movie counts |
| `GET` | `/movies/trending` | Top popular movies |
| `GET` | `/movies/top-rated` | Highest-rated movies (with minimum vote threshold) |
| `GET` | `/movies/stats` | Discovery dashboard KPIs and top genres |
| `GET` | `/recommendations/{movie_id}?top_n=10` | Top-N similar movies by TMDB ID |
| `GET` | `/recommendations/by-title/{title}?top_n=10` | Top-N similar movies by title |
| `GET` | `/watchlist?user_id=...` | Retrieve a user's personal watchlist |
| `POST` | `/watchlist` | Add a movie to the watchlist |
| `DELETE` | `/watchlist/{movie_id}?user_id=...` | Remove a movie from the watchlist |
| `POST` | `/ratings` | Submit or update a rating (1.0–5.0) and optional review |
| `GET` | `/ratings?user_id=...` | Retrieve all ratings for a user + average score |
| `GET` | `/ratings/{movie_id}?user_id=...` | Get a user's rating for a specific movie |
| `DELETE` | `/ratings/{movie_id}?user_id=...` | Delete a user's rating |

---

## Local Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables (optional)
```bash
cp .env.example .env
```
Add your free **TMDB API key** from https://www.themoviedb.org/settings/api to enable live HD movie posters (optional — stylized genre-gradient poster cards work automatically without a key).

### 4. Download the TMDB 5000 dataset
```bash
python scripts/download_dataset.py
```
> **Note:** You can also download manually from Kaggle ([tmdb/tmdb-movie-metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)) and place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `data/raw/`.

### 5. Preprocess data, seed SQLite DB & verify ML model
```bash
python scripts/train_model.py
```

### 6. Start the FastAPI backend
```bash
uvicorn backend.main:app --reload --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 7. Start the Streamlit frontend (in a new terminal)
```bash
streamlit run frontend/app.py
```
- Web App: `http://localhost:8501`

---

## Running Tests & API Verification

### Automated Pytest Suite
```bash
pytest -v
```
Tests run against an isolated in-memory SQLite database so local data is never touched.

### Postman Collection
Import `postman/movie_recommender.postman_collection.json` into Postman. The collection uses `{{baseUrl}}`, `{{userId}}`, and `{{movieId}}` variables pre-configured for local testing.

---

## Cloud Deployment Guide

### 1. Backend + PostgreSQL on Render
1. Push this repository to GitHub.
2. In **Render**, click **New → Blueprint** and select this repository.
3. Render automatically reads `render.yaml` to provision:
   - A managed **PostgreSQL** database (`cinematch-db`).
   - The **FastAPI web service** (`cinematch-api`) wired via `DATABASE_URL`.
4. (Optional) Add your `TMDB_API_KEY` in the service's Environment tab.
5. Note your deployed API URL (e.g., `https://cinematch-api.onrender.com`).

> **Dataset on Render:** Either commit `data/processed/movies_processed.csv` to the repo (compact ~3–5 MB) so Render seeds PostgreSQL automatically on first startup, or run `python scripts/download_dataset.py && python scripts/train_model.py` during setup.

### 2. Frontend on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repository.
2. Set:
   - **Main file path:** `frontend/app.py`
   - **Requirements file:** use `requirements-frontend.txt` (or install from `requirements.txt`).
3. Under **Advanced Settings → Secrets**, add:
   ```toml
   BACKEND_API_URL = "https://cinematch-api.onrender.com"
   ```
4. Click **Deploy**!

---

## License

This project is licensed under the [MIT License](LICENSE).
Movie dataset credit: [TMDB 5000 Movie Dataset on Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata).

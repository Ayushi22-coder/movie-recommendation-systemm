"""Custom cinema-inspired dark CSS and fallback poster card helpers."""

from __future__ import annotations

import html

GENRE_GRADIENTS = {
    "Action": ("#7f1d1d", "#1e1b4b"),
    "Adventure": ("#065f46", "#0f172a"),
    "Animation": ("#9a3412", "#312e81"),
    "Comedy": ("#854d0e", "#1e293b"),
    "Crime": ("#1f2937", "#450a0a"),
    "Documentary": ("#134e4a", "#0f172a"),
    "Drama": ("#3b0764", "#0f172a"),
    "Family": ("#0369a1", "#1e1b4b"),
    "Fantasy": ("#4c1d95", "#0c4a6e"),
    "History": ("#78350f", "#1c1917"),
    "Horror": ("#450a0a", "#09090b"),
    "Music": ("#831843", "#1e1b4b"),
    "Mystery": ("#1e3a8a", "#09090b"),
    "Romance": ("#9f1239", "#3b0764"),
    "Science Fiction": ("#0e7490", "#1e1b4b"),
    "Thriller": ("#334155", "#0f172a"),
    "War": ("#3f6212", "#1c1917"),
    "Western": ("#7c2d12", "#1c1917"),
}

DEFAULT_GRADIENT = ("#1e293b", "#09090b")


CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #161f38 0%, #0b0f19 48%, #070a12 100%);
        color: #f1f5f9;
    }

    section[data-testid="stSidebar"] {
        background: #0d1322;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    .cine-hero {
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        background: linear-gradient(125deg, rgba(229, 9, 20, 0.18), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(229, 9, 20, 0.35);
        margin-bottom: 1.25rem;
    }
    .cine-hero h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .cine-hero p {
        margin: 0.45rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }

    .kpi-card {
        background: rgba(20, 27, 45, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }

    .poster-frame {
        position: relative;
        width: 100%;
        aspect-ratio: 2 / 3;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.4);
        margin-bottom: 0.55rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 0.9rem;
    }
    .poster-img-wrap {
        width: 100%;
        aspect-ratio: 2 / 3;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.4);
        margin-bottom: 0.55rem;
        background: #0f172a;
    }
    .poster-img-wrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .poster-title {
        font-size: 1.05rem;
        font-weight: 800;
        line-height: 1.2;
        color: #f8fafc;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.65);
    }
    .poster-meta {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: rgba(241, 245, 249, 0.85);
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin: 0.3rem 0 0.4rem 0;
    }
    .genre-pill {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.15);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .sim-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        background: rgba(34, 197, 94, 0.16);
        color: #86efac;
        border: 1px solid rgba(34, 197, 94, 0.38);
    }
    .rating-pill {
        display: inline-block;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        background: rgba(245, 197, 24, 0.16);
        color: #fde047;
        border: 1px solid rgba(245, 197, 24, 0.36);
    }
    .detail-box {
        background: rgba(20, 27, 45, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 1.4rem;
        margin-bottom: 1.2rem;
    }
    .card-title-clamp {
        font-size: 0.96rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.2rem 0 0.1rem 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .card-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-bottom: 0.45rem;
    }
    .status-online {
        background: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #86efac;
        border-radius: 10px;
        padding: 0.5rem 0.7rem;
        font-size: 0.8rem;
    }
    .status-offline {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.35);
        color: #fca5a5;
        border-radius: 10px;
        padding: 0.5rem 0.7rem;
        font-size: 0.8rem;
    }
</style>
"""


def render_poster_html(movie: dict) -> str:
    """Render either a TMDB poster image or a stylized genre-gradient poster card."""
    title = html.escape(movie.get("title", "Untitled"))
    poster_url = movie.get("poster_url")
    if poster_url:
        safe_url = html.escape(poster_url)
        return (
            f'<div class="poster-img-wrap">'
            f'<img src="{safe_url}" alt="{title} poster" loading="lazy" />'
            f"</div>"
        )

    genres = movie.get("genres") or []
    primary_genre = genres[0] if genres else "Cinema"
    c1, c2 = GENRE_GRADIENTS.get(primary_genre, DEFAULT_GRADIENT)
    year = movie.get("release_year") or "N/A"
    score = movie.get("vote_average") or 0.0
    director = html.escape(movie.get("director") or "")
    footer = f"Dir. {director}" if director else html.escape(primary_genre)

    return (
        f'<div class="poster-frame" style="background: linear-gradient(155deg, {c1}, {c2});">'
        f'  <div style="display:flex; justify-content:space-between; align-items:center;">'
        f'    <span class="poster-meta">{html.escape(primary_genre)}</span>'
        f'    <span class="rating-pill">★ {score:.1f}</span>'
        f"  </div>"
        f'  <div class="poster-title">{title}</div>'
        f'  <div style="display:flex; justify-content:space-between; align-items:center;">'
        f'    <span class="poster-meta">{year}</span>'
        f'    <span class="poster-meta" style="max-width:65%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{footer}</span>'
        f"  </div>"
        f"</div>"
    )

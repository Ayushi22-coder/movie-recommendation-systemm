"""CineMatch - Streamlit Web Application for Movie Discovery & ML Recommendations."""

from __future__ import annotations

import html
import sys
from pathlib import Path

# Ensure repository root is importable when launched via `streamlit run frontend/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import BackendAPIError, MovieAPIClient, get_default_api_url
from frontend.styles import CUSTOM_CSS, render_poster_html

st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------- Session State ----------------
if "selected_movie_id" not in st.session_state:
    st.session_state.selected_movie_id = None
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Discover Dashboard"


def jump_to_movie(movie_id: int) -> None:
    st.session_state.selected_movie_id = movie_id
    st.session_state.nav_page = "Search & Recommend"


def render_movie_grid(
    movies: list[dict],
    *,
    cols_per_row: int = 5,
    key_prefix: str = "grid",
    show_similarity: bool = False,
) -> None:
    """Render a responsive grid of styled movie cards."""
    if not movies:
        st.info("No movies found matching your criteria.")
        return

    for row_start in range(0, len(movies), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for col, movie in zip(cols, movies[row_start : row_start + cols_per_row]):
            with col:
                st.markdown(render_poster_html(movie), unsafe_allow_html=True)
                title = html.escape(movie["title"])
                year = movie.get("release_year") or "—"
                score = movie.get("vote_average", 0.0)
                st.markdown(
                    f'<div class="card-title-clamp" title="{title}">{title}</div>'
                    f'<div class="card-sub">{year} &nbsp;•&nbsp; ★ {score:.1f}/10</div>',
                    unsafe_allow_html=True,
                )
                if show_similarity and "similarity_score" in movie:
                    pct = movie["similarity_score"] * 100
                    st.markdown(
                        f'<span class="sim-pill">{pct:.1f}% Match</span>',
                        unsafe_allow_html=True,
                    )
                st.button(
                    "Explore",
                    key=f"{key_prefix}_{movie['id']}_{row_start}",
                    use_container_width=True,
                    on_click=jump_to_movie,
                    args=(movie["id"],),
                )


def render_discover_page(client: MovieAPIClient, user_id: str) -> None:
    st.markdown(
        '<div class="cine-hero">'
        "<h1>🎬 CineMatch Discovery Dashboard</h1>"
        "<p>Discover movies, explore genres, and get intelligent TF-IDF & Cosine Similarity recommendations.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    stats = client.get_stats(user_id)
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        ("Total Movies", f"{stats['total_movies']:,}"),
        ("Genres", f"{stats['total_genres']}"),
        ("Avg TMDB Rating", f"★ {stats['avg_rating']:.2f}"),
        ("My Watchlist", f"{stats['total_watchlist_items']}"),
        ("My Ratings", f"{stats['total_user_ratings']}"),
    ]
    for col, (label, value) in zip((k1, k2, k3, k4, k5), kpis):
        with col:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    chart_col, insight_col = st.columns([3, 2], gap="large")
    with chart_col:
        st.subheader("Top Genres in Catalog")
        if stats["top_genres"]:
            df_genres = pd.DataFrame(stats["top_genres"])
            fig = px.bar(
                df_genres,
                x="genre",
                y="count",
                color="count",
                color_continuous_scale="Reds",
                labels={"genre": "Genre", "count": "Movies"},
            )
            fig.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=15, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    with insight_col:
        st.subheader("Catalog Overview")
        year_range = (
            f"{stats['year_min']} – {stats['year_max']}"
            if stats["year_min"] and stats["year_max"]
            else "N/A"
        )
        st.markdown(
            f"""
            <div class="detail-box">
                <p><strong>📅 Release Span:</strong> {year_range}</p>
                <p><strong>🤖 ML Engine:</strong> Content-Based Filtering</p>
                <p><strong>📐 Vectorizer:</strong> TF-IDF (1–2 n-grams, L2 norm)</p>
                <p><strong>📏 Metric:</strong> Cosine Similarity</p>
                <p><strong>🖼️ Posters:</strong> TMDB API with smart fallback cards</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("🔥 Trending Now")
    trending = client.get_trending(limit=5)
    render_movie_grid(trending, cols_per_row=5, key_prefix="trending")

    st.markdown("")
    st.subheader("🏆 Critically Acclaimed")
    top_rated = client.get_top_rated(limit=5)
    render_movie_grid(top_rated, cols_per_row=5, key_prefix="toprated")

    st.markdown("---")
    st.subheader("🎞️ Browse & Filter Catalog")
    genres_resp = client.get_genres()
    genre_options = ["All"] + [g["genre"] for g in genres_resp]

    f1, f2, f3, f4 = st.columns([2, 1.5, 1.5, 1])
    with f1:
        selected_genre = st.selectbox("Genre", genre_options, index=0)
    with f2:
        sort_by = st.selectbox(
            "Sort By",
            options=["popularity", "vote_average", "release_year", "title"],
            format_func=lambda x: {
                "popularity": "Popularity",
                "vote_average": "TMDB Rating",
                "release_year": "Release Year",
                "title": "Title (A-Z)",
            }[x],
        )
    with f3:
        min_rating = st.slider("Minimum TMDB Rating", 0.0, 9.0, 0.0, 0.5)
    with f4:
        page = st.number_input("Page", min_value=1, value=1, step=1)

    order = "asc" if sort_by == "title" else "desc"
    listing = client.list_movies(
        page=int(page),
        page_size=10,
        genre=selected_genre,
        min_rating=min_rating,
        sort_by=sort_by,
        order=order,
    )
    st.caption(
        f"Showing {len(listing['items'])} of {listing['total']:,} movies (Page {listing['page']})"
    )
    render_movie_grid(listing["items"], cols_per_row=5, key_prefix="browse")


def render_search_recommend_page(client: MovieAPIClient, user_id: str) -> None:
    st.markdown(
        '<div class="cine-hero">'
        "<h1>🔍 Search & ML Recommendations</h1>"
        "<p>Search any movie by title, inspect details, manage your watchlist, rate it, and discover similar films.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    c_search, c_topn = st.columns([4, 1.3])
    with c_search:
        query = st.text_input(
            "Search movies by title",
            placeholder="Try: Inception, Avatar, The Dark Knight, Interstellar...",
        )
    with c_topn:
        top_n = st.selectbox("Recommendations", options=[5, 10, 15], index=1)

    search_results: list[dict] = []
    if query.strip():
        search_results = client.search_movies(query.strip(), limit=15)
        if not search_results:
            st.warning(f"No movies matched '{query}'. Try another title.")
        else:
            options = {
                f"{m['title']} ({m.get('release_year') or 'N/A'}) — ★ {m['vote_average']:.1f}": m["id"]
                for m in search_results
            }
            chosen_label = st.selectbox("Select a matching movie:", list(options.keys()))
            if chosen_label:
                st.session_state.selected_movie_id = options[chosen_label]

    movie_id = st.session_state.selected_movie_id
    if not movie_id:
        st.info("Search for a movie above, or click **Explore** on any movie from the Discover Dashboard.")
        st.subheader("Quick Picks")
        quick = client.get_trending(limit=5)
        render_movie_grid(quick, cols_per_row=5, key_prefix="quickpick")
        return

    detail = client.get_movie(movie_id, user_id=user_id)

    st.markdown("")
    left, right = st.columns([1.2, 2.8], gap="large")
    with left:
        st.markdown(render_poster_html(detail), unsafe_allow_html=True)

        if detail["in_watchlist"]:
            if st.button("✅ In Watchlist — Remove", use_container_width=True, key="wl_rm"):
                client.remove_from_watchlist(movie_id, user_id=user_id)
                st.toast("Removed from watchlist.")
                st.rerun()
        else:
            if st.button("➕ Add to Watchlist", type="primary", use_container_width=True, key="wl_add"):
                client.add_to_watchlist(movie_id, user_id=user_id)
                st.toast("Added to watchlist!")
                st.rerun()

    with right:
        tagline_html = (
            f'<p style="color:#94a3b8; font-style:italic; margin-top:-0.4rem;">“{html.escape(detail["tagline"])}”</p>'
            if detail.get("tagline")
            else ""
        )
        genres_html = "".join(
            f'<span class="genre-pill">{html.escape(g)}</span>' for g in detail.get("genres", [])
        )
        community_txt = (
            f"★ {detail['community_avg_rating']:.1f}/5 ({detail['community_rating_count']} user ratings)"
            if detail.get("community_avg_rating") is not None
            else "No user ratings yet"
        )
        runtime_txt = f"{int(detail['runtime'])} min" if detail.get("runtime") else "N/A"
        cast_txt = ", ".join(detail.get("cast", [])) or "N/A"
        budget_txt = f"${detail['budget']:,.0f}" if detail.get("budget") else "N/A"
        revenue_txt = f"${detail['revenue']:,.0f}" if detail.get("revenue") else "N/A"

        st.markdown(
            f"""
            <div class="detail-box">
                <h2 style="margin:0 0 0.4rem 0; color:#fff;">{html.escape(detail['title'])}
                    <span style="color:#94a3b8; font-weight:400; font-size:1.3rem;">({detail.get('release_year') or 'N/A'})</span>
                </h2>
                {tagline_html}
                <div class="badge-row">
                    <span class="rating-pill">★ {detail['vote_average']:.1f} / 10 TMDB ({detail['vote_count']:,} votes)</span>
                    {genres_html}
                </div>
                <p style="margin-top:0.8rem; line-height:1.6; color:#e2e8f0;">
                    {html.escape(detail.get('overview') or 'No overview available.')}
                </p>
                <hr style="border-color: rgba(148,163,184,0.16);" />
                <p style="margin:0.25rem 0;"><strong>Director:</strong> {html.escape(detail.get('director') or 'N/A')}</p>
                <p style="margin:0.25rem 0;"><strong>Top Cast:</strong> {html.escape(cast_txt)}</p>
                <p style="margin:0.25rem 0;"><strong>Runtime:</strong> {runtime_txt} &nbsp;|&nbsp;
                    <strong>Language:</strong> {html.escape(detail.get('original_language', 'en').upper())} &nbsp;|&nbsp;
                    <strong>Budget:</strong> {budget_txt} &nbsp;|&nbsp;
                    <strong>Revenue:</strong> {revenue_txt}</p>
                <p style="margin:0.25rem 0;"><strong>Community Rating:</strong> {community_txt}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("⭐ Rate or Review This Movie", expanded=detail["user_rating"] is not None):
            with st.form(key=f"rate_form_{movie_id}"):
                initial_val = float(detail["user_rating"]) if detail["user_rating"] else 4.0
                rating_val = st.slider("Your Rating (Stars)", 1.0, 5.0, initial_val, 0.5)
                review_txt = st.text_area(
                    "Optional Review",
                    value=detail.get("user_review") or "",
                    placeholder="Share what you liked or disliked...",
                    max_chars=1000,
                )
                submitted = st.form_submit_button("Save Rating", type="primary")
                if submitted:
                    client.submit_rating(
                        movie_id=movie_id,
                        user_id=user_id,
                        rating=rating_val,
                        review=review_txt or None,
                    )
                    st.toast("Rating saved!")
                    st.rerun()

    st.markdown("---")
    st.subheader(f"🤖 Top {top_n} Similar Movies to {detail['title']}")
    st.caption("Ranked using Content-Based Filtering (TF-IDF Vectorization + Cosine Similarity).")

    rec_payload = client.get_recommendations(movie_id, top_n=top_n)
    recs = rec_payload["recommendations"]
    render_movie_grid(recs, cols_per_row=5, key_prefix="rec", show_similarity=True)


def render_watchlist_page(client: MovieAPIClient, user_id: str) -> None:
    st.markdown(
        '<div class="cine-hero">'
        "<h1>📌 My Personal Watchlist</h1>"
        f"<p>Saved movies for <strong>{html.escape(user_id)}</strong>. Jump straight to recommendations or remove watched titles.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    payload = client.get_watchlist(user_id=user_id)
    items = payload["items"]
    st.metric("Saved Movies", payload["total"])

    if not items:
        st.info("Your watchlist is empty. Search for a movie and click **Add to Watchlist**!")
        return

    for entry in items:
        movie = entry["movie"]
        c_poster, c_info, c_actions = st.columns([0.9, 3.6, 1.3], gap="medium")
        with c_poster:
            st.markdown(render_poster_html(movie), unsafe_allow_html=True)
        with c_info:
            genres = ", ".join(movie.get("genres", [])) or "N/A"
            overview = (movie.get("overview") or "")[:280]
            if len(movie.get("overview") or "") > 280:
                overview += "..."
            st.markdown(f"### {movie['title']} ({movie.get('release_year') or 'N/A'})")
            st.markdown(f"**★ {movie['vote_average']:.1f}/10** &nbsp;•&nbsp; {genres}")
            st.caption(overview)
        with c_actions:
            st.write("")
            st.button(
                "Explore & Similar",
                key=f"wl_exp_{movie['id']}",
                use_container_width=True,
                on_click=jump_to_movie,
                args=(movie["id"],),
            )
            if st.button("Remove", key=f"wl_del_{movie['id']}", use_container_width=True):
                client.remove_from_watchlist(movie["id"], user_id=user_id)
                st.toast(f"Removed {movie['title']}.")
                st.rerun()
        st.markdown("---")


def render_ratings_page(client: MovieAPIClient, user_id: str) -> None:
    st.markdown(
        '<div class="cine-hero">'
        "<h1>⭐ My Movie Ratings</h1>"
        f"<p>Personal ratings and reviews recorded by <strong>{html.escape(user_id)}</strong>.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    payload = client.get_ratings(user_id=user_id)
    items = payload["items"]

    m1, m2 = st.columns(2)
    m1.metric("Total Rated Movies", payload["total"])
    m2.metric(
        "Average Rating Given",
        f"{payload['average_rating']:.2f} / 5" if payload["average_rating"] else "—",
    )

    if not items:
        st.info("You haven't rated any movies yet. Open a movie on **Search & Recommend** to rate it!")
        return

    df_ratings = pd.DataFrame(
        [{"Rating": entry["rating"], "Title": entry["movie"]["title"]} for entry in items]
    )
    fig = px.histogram(
        df_ratings,
        x="Rating",
        nbins=9,
        title="Your Rating Distribution",
        color_discrete_sequence=["#f5c518"],
    )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    for entry in items:
        movie = entry["movie"]
        c_poster, c_info, c_actions = st.columns([0.9, 3.6, 1.3], gap="medium")
        with c_poster:
            st.markdown(render_poster_html(movie), unsafe_allow_html=True)
        with c_info:
            stars = "⭐" * int(round(entry["rating"]))
            st.markdown(f"### {movie['title']} ({movie.get('release_year') or 'N/A'})")
            st.markdown(f"**Your Rating:** {stars} **{entry['rating']:.1f} / 5.0**")
            if entry.get("review"):
                st.write(f"_{entry['review']}_")
        with c_actions:
            st.write("")
            st.button(
                "View Movie",
                key=f"rt_exp_{movie['id']}",
                use_container_width=True,
                on_click=jump_to_movie,
                args=(movie["id"],),
            )
            if st.button("Delete Rating", key=f"rt_del_{movie['id']}", use_container_width=True):
                client.delete_rating(movie["id"], user_id=user_id)
                st.toast(f"Deleted rating for {movie['title']}.")
                st.rerun()
        st.markdown("---")


def main() -> None:
    default_api = get_default_api_url()
    with st.sidebar:
        st.markdown("## 🎬 CineMatch")
        st.caption("ML Movie Recommendation System")
        st.markdown("---")

        pages = [
            "Discover Dashboard",
            "Search & Recommend",
            "My Watchlist",
            "My Ratings",
        ]
        selected_nav = st.radio(
            "Navigation",
            pages,
            index=pages.index(st.session_state.nav_page),
        )
        st.session_state.nav_page = selected_nav

        st.markdown("---")
        user_id = st.text_input("Active User Profile", value="default_user").strip() or "default_user"
        api_url = st.text_input("Backend API URL", value=default_api).strip() or default_api

        client = MovieAPIClient(base_url=api_url)
        backend_ok = False
        try:
            health = client.health()
            backend_ok = health.get("status") == "ok"
            st.markdown(
                f'<div class="status-online">● API Online<br/>'
                f'{health.get("movies_loaded", 0):,} movies · '
                f'Model {"ready" if health.get("model_ready") else "loading"}<br/>'
                f'TMDB Posters: {"Active" if health.get("tmdb_api_configured") else "Fallback cards"}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"[Open Swagger API Docs]({api_url}/docs)")
        except BackendAPIError:
            st.markdown(
                '<div class="status-offline">● API Offline<br/>'
                "Run: <code>uvicorn backend.main:app --reload</code></div>",
                unsafe_allow_html=True,
            )

    if not backend_ok:
        st.error(
            f"Unable to connect to the FastAPI backend at `{api_url}`. "
            "Start the backend server and refresh this page."
        )
        st.code("uvicorn backend.main:app --reload --port 8000", language="bash")
        return

    try:
        if selected_nav == "Discover Dashboard":
            render_discover_page(client, user_id)
        elif selected_nav == "Search & Recommend":
            render_search_recommend_page(client, user_id)
        elif selected_nav == "My Watchlist":
            render_watchlist_page(client, user_id)
        elif selected_nav == "My Ratings":
            render_ratings_page(client, user_id)
    except BackendAPIError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()

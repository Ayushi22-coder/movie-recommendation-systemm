"""Personal watchlist management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from backend.database import get_db
from backend.models import Movie, WatchlistItem
from backend.routers.serializers import serialize_movie_summary
from backend.schemas import (
    MessageResponse,
    WatchlistCreate,
    WatchlistItemResponse,
    WatchlistResponse,
)

router = APIRouter(prefix="/watchlist", tags=["Watchlist"])


@router.get("", response_model=WatchlistResponse, summary="Retrieve user watchlist")
def get_watchlist(
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> WatchlistResponse:
    entries = (
        db.scalars(
            select(WatchlistItem)
            .options(joinedload(WatchlistItem.movie))
            .where(WatchlistItem.user_id == user_id)
            .order_by(desc(WatchlistItem.added_at))
        )
        .unique()
        .all()
    )

    items = [
        WatchlistItemResponse(
            id=entry.id,
            user_id=entry.user_id,
            movie_id=entry.movie_id,
            added_at=entry.added_at,
            movie=serialize_movie_summary(entry.movie),
        )
        for entry in entries
    ]
    return WatchlistResponse(user_id=user_id, total=len(items), items=items)


@router.post(
    "",
    response_model=WatchlistItemResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a movie to the watchlist",
)
def add_to_watchlist(
    payload: WatchlistCreate,
    db: Session = Depends(get_db),
) -> WatchlistItemResponse:
    movie = db.get(Movie, payload.movie_id)
    if not movie:
        raise HTTPException(
            status_code=404, detail=f"Movie with id {payload.movie_id} not found."
        )

    existing = db.scalar(
        select(WatchlistItem).where(
            WatchlistItem.user_id == payload.user_id,
            WatchlistItem.movie_id == payload.movie_id,
        )
    )
    if existing:
        return WatchlistItemResponse(
            id=existing.id,
            user_id=existing.user_id,
            movie_id=existing.movie_id,
            added_at=existing.added_at,
            movie=serialize_movie_summary(movie),
        )

    entry = WatchlistItem(user_id=payload.user_id, movie_id=payload.movie_id)
    db.add(entry)
    db.commit()
    db.refresh(entry)

    return WatchlistItemResponse(
        id=entry.id,
        user_id=entry.user_id,
        movie_id=entry.movie_id,
        added_at=entry.added_at,
        movie=serialize_movie_summary(movie),
    )


@router.delete(
    "/{movie_id}",
    response_model=MessageResponse,
    summary="Remove a movie from the watchlist",
)
def remove_from_watchlist(
    movie_id: int,
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> MessageResponse:
    entry = db.scalar(
        select(WatchlistItem).where(
            WatchlistItem.user_id == user_id,
            WatchlistItem.movie_id == movie_id,
        )
    )
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Movie {movie_id} is not in {user_id}'s watchlist.",
        )

    db.delete(entry)
    db.commit()
    return MessageResponse(message=f"Removed movie {movie_id} from watchlist.")

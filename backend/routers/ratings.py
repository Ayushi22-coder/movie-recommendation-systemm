"""User movie rating and review endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from backend.database import get_db
from backend.models import Movie, UserRating
from backend.routers.serializers import serialize_movie_summary
from backend.schemas import (
    MessageResponse,
    RatingCreate,
    RatingResponse,
    RatingsListResponse,
)

router = APIRouter(prefix="/ratings", tags=["Ratings"])


@router.post(
    "",
    response_model=RatingResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit or update a movie rating",
)
def submit_rating(
    payload: RatingCreate,
    db: Session = Depends(get_db),
) -> RatingResponse:
    movie = db.get(Movie, payload.movie_id)
    if not movie:
        raise HTTPException(
            status_code=404, detail=f"Movie with id {payload.movie_id} not found."
        )

    existing = db.scalar(
        select(UserRating).where(
            UserRating.user_id == payload.user_id,
            UserRating.movie_id == payload.movie_id,
        )
    )

    if existing:
        existing.rating = round(payload.rating, 1)
        existing.review = payload.review.strip() if payload.review else None
        db.add(existing)
        db.commit()
        db.refresh(existing)
        entry = existing
    else:
        entry = UserRating(
            user_id=payload.user_id,
            movie_id=payload.movie_id,
            rating=round(payload.rating, 1),
            review=payload.review.strip() if payload.review else None,
        )
        db.add(entry)
        db.commit()
        db.refresh(entry)

    return RatingResponse(
        id=entry.id,
        user_id=entry.user_id,
        movie_id=entry.movie_id,
        rating=entry.rating,
        review=entry.review,
        created_at=entry.created_at,
        updated_at=entry.updated_at,
        movie=serialize_movie_summary(movie),
    )


@router.get("", response_model=RatingsListResponse, summary="List all ratings for a user")
def list_ratings(
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> RatingsListResponse:
    entries = (
        db.scalars(
            select(UserRating)
            .options(joinedload(UserRating.movie))
            .where(UserRating.user_id == user_id)
            .order_by(desc(UserRating.updated_at))
        )
        .unique()
        .all()
    )

    items = [
        RatingResponse(
            id=entry.id,
            user_id=entry.user_id,
            movie_id=entry.movie_id,
            rating=entry.rating,
            review=entry.review,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
            movie=serialize_movie_summary(entry.movie),
        )
        for entry in entries
    ]
    avg = round(sum(i.rating for i in items) / len(items), 2) if items else None
    return RatingsListResponse(
        user_id=user_id, total=len(items), average_rating=avg, items=items
    )


@router.get("/{movie_id}", response_model=RatingResponse, summary="Get user's rating for a movie")
def get_rating(
    movie_id: int,
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> RatingResponse:
    entry = db.scalar(
        select(UserRating)
        .options(joinedload(UserRating.movie))
        .where(UserRating.user_id == user_id, UserRating.movie_id == movie_id)
    )
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"No rating found for movie {movie_id} by user {user_id}.",
        )

    return RatingResponse(
        id=entry.id,
        user_id=entry.user_id,
        movie_id=entry.movie_id,
        rating=entry.rating,
        review=entry.review,
        created_at=entry.created_at,
        updated_at=entry.updated_at,
        movie=serialize_movie_summary(entry.movie),
    )


@router.delete(
    "/{movie_id}",
    response_model=MessageResponse,
    summary="Delete a user's rating for a movie",
)
def delete_rating(
    movie_id: int,
    user_id: str = Query(default="default_user", min_length=1, max_length=100),
    db: Session = Depends(get_db),
) -> MessageResponse:
    entry = db.scalar(
        select(UserRating).where(
            UserRating.user_id == user_id, UserRating.movie_id == movie_id
        )
    )
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"No rating found for movie {movie_id} by user {user_id}.",
        )

    db.delete(entry)
    db.commit()
    return MessageResponse(message=f"Deleted rating for movie {movie_id}.")

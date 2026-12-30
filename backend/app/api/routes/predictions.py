"""Prediction history routes (scoped to the authenticated user)."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session, select

from app.core.security import get_current_user
from app.db.session import get_session
from app.models.tables import Prediction, User
from app.schemas.prediction import PredictionDetailResponse, PredictionResponse

router = APIRouter(prefix="/predictions", tags=["Prediction History"])


@router.get("", response_model=list[PredictionResponse])
def list_predictions(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
    limit: int = 100,
) -> list[PredictionResponse]:
    stmt = (
        select(Prediction)
        .where(Prediction.user_id == current_user.id)
        .order_by(Prediction.created_at.desc())
        .limit(min(limit, 500))
    )
    rows = session.exec(stmt).all()
    return [
        PredictionResponse(
            id=row.id,
            task_type=row.task_type,
            model_name=row.model_name,
            predicted_label=row.predicted_label,
            confidence=row.confidence,
            probabilities=json.loads(row.probabilities_json or "{}"),
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.get("/{prediction_id}", response_model=PredictionDetailResponse)
def get_prediction(
    prediction_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
) -> PredictionDetailResponse:
    row = session.exec(
        select(Prediction).where(
            Prediction.id == prediction_id,
            Prediction.user_id == current_user.id,
        )
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction record not found.",
        )

    return PredictionDetailResponse(
        id=row.id,
        task_type=row.task_type,
        model_name=row.model_name,
        predicted_label=row.predicted_label,
        confidence=row.confidence,
        probabilities=json.loads(row.probabilities_json or "{}"),
        input_summary=json.loads(row.input_summary_json or "{}"),
        created_at=row.created_at,
    )

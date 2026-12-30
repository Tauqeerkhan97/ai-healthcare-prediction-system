"""Prediction routes for ML, ANN, CNN, and SimpleRNN."""

from __future__ import annotations

import json
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlmodel import Session

from app.core.config import settings
from app.core.security import get_current_user
from app.db.session import get_session
from app.models.tables import Prediction, User
from app.schemas.prediction import (
    PredictionResponse,
    SequenceRNNRequest,
    TabularANNRequest,
    TabularMLRequest,
)
from app.services.inference import registry

router = APIRouter(prefix="/predict", tags=["Predictions"])

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def _save_prediction(
    session: Session,
    user_id: int,
    task_type: str,
    model_name: str,
    label: str,
    confidence: float,
    probabilities: dict[str, float],
    input_summary: dict,
) -> PredictionResponse:
    record = Prediction(
        user_id=user_id,
        task_type=task_type,
        model_name=model_name,
        predicted_label=label,
        confidence=confidence,
        probabilities_json=json.dumps(probabilities),
        input_summary_json=json.dumps(input_summary),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return PredictionResponse(
        id=record.id,
        task_type=record.task_type,
        model_name=record.model_name,
        predicted_label=record.predicted_label,
        confidence=record.confidence,
        probabilities=probabilities,
        created_at=record.created_at,
    )


@router.post("/tabular/ml", response_model=PredictionResponse)
def predict_tabular_ml(
    payload: TabularMLRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
) -> PredictionResponse:
    feat_dict = payload.features.to_feature_dict()
    label, confidence, probs = registry.predict_tabular_ml(payload.model_name, feat_dict)
    return _save_prediction(
        session=session,
        user_id=current_user.id,
        task_type="tabular_ml",
        model_name=payload.model_name,
        label=label,
        confidence=confidence,
        probabilities=probs,
        input_summary=feat_dict,
    )


@router.post("/tabular/ann", response_model=PredictionResponse)
def predict_tabular_ann(
    payload: TabularANNRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
) -> PredictionResponse:
    feat_dict = payload.features.to_feature_dict()
    label, confidence, probs = registry.predict_tabular_ann(feat_dict)
    return _save_prediction(
        session=session,
        user_id=current_user.id,
        task_type="tabular_ann",
        model_name="ann_mlp",
        label=label,
        confidence=confidence,
        probabilities=probs,
        input_summary=feat_dict,
    )


@router.post("/image/cnn", response_model=PredictionResponse)
async def predict_image_cnn(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
    file: UploadFile = File(...),
) -> PredictionResponse:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only JPEG and PNG chest X-ray images are supported.",
        )

    raw_bytes = await file.read()
    max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum allowed size of {settings.MAX_IMAGE_SIZE_MB} MB.",
        )

    # Never trust original filename and never store raw medical image on disk
    safe_ref = f"xray_{uuid.uuid4().hex[:12]}"
    label, confidence, probs = registry.predict_image_cnn(raw_bytes)

    return _save_prediction(
        session=session,
        user_id=current_user.id,
        task_type="image_cnn",
        model_name="cnn_chest_xray",
        label=label,
        confidence=confidence,
        probabilities=probs,
        input_summary={
            "upload_ref": safe_ref,
            "content_type": file.content_type,
            "size_bytes": len(raw_bytes),
        },
    )


@router.post("/sequence/rnn", response_model=PredictionResponse)
def predict_sequence_rnn(
    payload: SequenceRNNRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
) -> PredictionResponse:
    label, confidence, probs = registry.predict_sequence_rnn(payload.sequence)
    summary = {
        "sequence_length": len(payload.sequence),
        "min_val": round(min(payload.sequence), 4),
        "max_val": round(max(payload.sequence), 4),
    }
    return _save_prediction(
        session=session,
        user_id=current_user.id,
        task_type="sequence_rnn",
        model_name="simple_rnn_ecg",
        label=label,
        confidence=confidence,
        probabilities=probs,
        input_summary=summary,
    )

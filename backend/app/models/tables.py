"""SQLModel database tables: users, predictions, model_runs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True, max_length=255)
    password_hash: str = Field(max_length=512)
    created_at: datetime = Field(default_factory=_utc_now)


class Prediction(SQLModel, table=True):
    __tablename__ = "predictions"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    task_type: str = Field(max_length=50)  # tabular_ml, tabular_ann, image_cnn, sequence_rnn
    model_name: str = Field(max_length=100)
    predicted_label: str = Field(max_length=100)
    confidence: float
    probabilities_json: str = Field(default="{}")
    input_summary_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=_utc_now, index=True)


class ModelRun(SQLModel, table=True):
    __tablename__ = "model_runs"

    id: Optional[int] = Field(default=None, primary_key=True)
    model_name: str = Field(max_length=100, index=True)
    dataset_version: str = Field(max_length=100)
    metrics_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=_utc_now)

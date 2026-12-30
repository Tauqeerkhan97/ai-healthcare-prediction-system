"""Pydantic schemas for predictions, history, and model metrics."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

YesNo = Literal["Yes", "No"]
GenderType = Literal["Male", "Female"]
MLModelName = Literal[
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "svm",
    "knn",
]


class DiabetesSymptomsInput(BaseModel):
    age: int = Field(ge=1, le=120, description="Age in years (1-120)")
    gender: GenderType
    polyuria: YesNo
    polydipsia: YesNo
    sudden_weight_loss: YesNo
    weakness: YesNo
    polyphagia: YesNo
    genital_thrush: YesNo
    visual_blurring: YesNo
    itching: YesNo
    irritability: YesNo
    delayed_healing: YesNo
    partial_paresis: YesNo
    muscle_stiffness: YesNo
    alopecia: YesNo
    obesity: YesNo

    def to_feature_dict(self) -> dict[str, Any]:
        return {
            "Age": self.age,
            "Gender": self.gender,
            "Polyuria": self.polyuria,
            "Polydipsia": self.polydipsia,
            "sudden weight loss": self.sudden_weight_loss,
            "weakness": self.weakness,
            "Polyphagia": self.polyphagia,
            "Genital thrush": self.genital_thrush,
            "visual blurring": self.visual_blurring,
            "Itching": self.itching,
            "Irritability": self.irritability,
            "delayed healing": self.delayed_healing,
            "partial paresis": self.partial_paresis,
            "muscle stiffness": self.muscle_stiffness,
            "Alopecia": self.alopecia,
            "Obesity": self.obesity,
        }


class TabularMLRequest(BaseModel):
    model_name: MLModelName = "random_forest"
    features: DiabetesSymptomsInput


class TabularANNRequest(BaseModel):
    features: DiabetesSymptomsInput


class SequenceRNNRequest(BaseModel):
    sequence: list[float] = Field(
        min_length=180,
        max_length=180,
        description="180-sample ECG beat window centered on R-peak",
    )

    @field_validator("sequence")
    @classmethod
    def check_finite(cls, values: list[float]) -> list[float]:
        for v in values:
            if not math.isfinite(v):
                raise ValueError("ECG sequence must contain only finite numeric values.")
        return values


class PredictionResponse(BaseModel):
    id: int
    task_type: str
    model_name: str
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    created_at: datetime
    disclaimer: str = (
        "Educational academic prototype only — not intended for real-world medical diagnosis."
    )


class PredictionDetailResponse(PredictionResponse):
    input_summary: dict[str, Any]

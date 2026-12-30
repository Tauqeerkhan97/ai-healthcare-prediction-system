"""Model evaluation metrics and sample demo data routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from app.core.config import settings
from app.services.inference import registry

router = APIRouter(prefix="/models", tags=["Model Evaluation"])


@router.get("/metrics")
def get_model_metrics() -> dict[str, Any]:
    return registry.load_all_metrics()


@router.get("/sample-ecg")
def get_sample_ecg_sequences() -> dict[str, list[float]]:
    sample_path = Path(settings.ARTIFACTS_DIR) / "rnn" / "sample_ecg_sequences.json"
    if not sample_path.exists():
        return {}
    with open(sample_path, "r", encoding="utf-8") as f:
        return json.load(f)

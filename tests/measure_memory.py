"""Measure RSS memory usage of FastAPI + TFLite inference backend."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import psutil

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

proc = psutil.Process(os.getpid())


def rss_mb() -> float:
    return proc.memory_info().rss / (1024 * 1024)


print(f"0. Baseline (before app import): {rss_mb():.1f} MB")

from app.main import app  # noqa: E402
from app.services.inference import registry  # noqa: E402

print(f"1. After FastAPI app import (lazy models unloaded): {rss_mb():.1f} MB")

sample_feats = {
    "Age": 48,
    "Gender": "Male",
    "Polyuria": "Yes",
    "Polydipsia": "Yes",
    "sudden weight loss": "Yes",
    "weakness": "Yes",
    "Polyphagia": "No",
    "Genital thrush": "No",
    "visual blurring": "Yes",
    "Itching": "No",
    "Irritability": "No",
    "delayed healing": "Yes",
    "partial paresis": "No",
    "muscle stiffness": "No",
    "Alopecia": "No",
    "Obesity": "No",
}

registry.predict_tabular_ml("random_forest", sample_feats)
print(f"2. After ML (Random Forest): {rss_mb():.1f} MB")

registry.predict_tabular_ann(sample_feats)
print(f"3. After ANN (TFLite): {rss_mb():.1f} MB")

import io
from PIL import Image

buf = io.BytesIO()
Image.new("RGB", (128, 128), color=(140, 140, 140)).save(buf, format="PNG")
registry.predict_image_cnn(buf.getvalue())
print(f"4. After CNN (TFLite): {rss_mb():.1f} MB")

import json

samples = json.loads((ROOT_DIR / "artifacts" / "rnn" / "sample_ecg_sequences.json").read_text())
registry.predict_sequence_rnn(next(iter(samples.values())))
print(f"5. After SimpleRNN (TFLite): {rss_mb():.1f} MB")

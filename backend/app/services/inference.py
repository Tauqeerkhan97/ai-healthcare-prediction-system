"""Model loading and inference service for ML (joblib) and DL (TFLite)."""

from __future__ import annotations

import io
import json
import sys
import threading
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    import ctypes
    for _dll in ("msvcp140.dll", "msvcp140_1.dll"):
        _p = Path(sys.prefix) / _dll
        if _p.exists():
            ctypes.WinDLL(str(_p))

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from PIL import Image, UnidentifiedImageError

try:
    from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter
except ImportError:  # pragma: no cover - fallback if full TF is installed
    import tensorflow as tf  # type: ignore

    TFLiteInterpreter = tf.lite.Interpreter

from app.core.config import settings

ML_MODEL_NAMES = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "svm",
    "knn",
)
CNN_IMG_SIZE = (128, 128)
CNN_LABELS = ["NORMAL", "PNEUMONIA"]
RNN_LABELS = ["Normal (N)", "Supraventricular (S)", "Ventricular (V)"]


class ModelRegistry:
    """Lazy-cached loader for trained scikit-learn (.joblib) and TFLite (.tflite) artifacts."""

    def __init__(self, artifacts_dir: str | Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self._cache: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._init_lock = threading.Lock()

    def _load_joblib(self, rel_path: str) -> Any:
        if rel_path not in self._cache:
            with self._init_lock:
                if rel_path not in self._cache:
                    full_path = self.artifacts_dir / rel_path
                    if not full_path.exists():
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Model artifact missing: {rel_path}. Run training first.",
                        )
                    self._cache[rel_path] = joblib.load(full_path)
        return self._cache[rel_path]

    def _run_tflite(self, rel_path: str, input_array: np.ndarray) -> np.ndarray:
        if rel_path not in self._cache:
            with self._init_lock:
                if rel_path not in self._cache:
                    full_path = self.artifacts_dir / rel_path
                    if not full_path.exists():
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"TFLite model artifact missing: {rel_path}. Run conversion first.",
                        )
                    interpreter = TFLiteInterpreter(model_path=str(full_path))
                    interpreter.allocate_tensors()
                    self._cache[rel_path] = interpreter
                    self._locks[rel_path] = threading.Lock()

        interpreter = self._cache[rel_path]
        lock = self._locks[rel_path]
        with lock:
            in_idx = interpreter.get_input_details()[0]["index"]
            out_idx = interpreter.get_output_details()[0]["index"]
            interpreter.set_tensor(in_idx, input_array.astype(np.float32))
            interpreter.invoke()
            return np.array(interpreter.get_tensor(out_idx), copy=True)

    def _preprocess_tabular(self, feature_dict: dict[str, Any]) -> np.ndarray:
        preprocessor = self._load_joblib("tabular/preprocessor.joblib")
        df = pd.DataFrame([feature_dict])
        return preprocessor.transform(df)

    def predict_tabular_ml(
        self, model_name: str, feature_dict: dict[str, Any]
    ) -> tuple[str, float, dict[str, float]]:
        if model_name not in ML_MODEL_NAMES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported ML model '{model_name}'. Choose from {ML_MODEL_NAMES}.",
            )
        X_proc = self._preprocess_tabular(feature_dict)
        model = self._load_joblib(f"tabular/{model_name}.joblib")

        pred_idx = int(model.predict(X_proc)[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_proc)[0]
            p_neg, p_pos = float(probs[0]), float(probs[1])
        else:
            p_pos = 1.0 if pred_idx == 1 else 0.0
            p_neg = 1.0 - p_pos

        label = "Positive" if pred_idx == 1 else "Negative"
        confidence = p_pos if pred_idx == 1 else p_neg
        return label, round(confidence, 4), {
            "Negative": round(p_neg, 4),
            "Positive": round(p_pos, 4),
        }

    def predict_tabular_ann(
        self, feature_dict: dict[str, Any]
    ) -> tuple[str, float, dict[str, float]]:
        X_proc = self._preprocess_tabular(feature_dict)
        out = self._run_tflite("tabular/ann_diabetes.tflite", X_proc)
        p_pos = float(out.ravel()[0])
        p_neg = 1.0 - p_pos
        label = "Positive" if p_pos >= 0.5 else "Negative"
        confidence = p_pos if label == "Positive" else p_neg
        return label, round(confidence, 4), {
            "Negative": round(p_neg, 4),
            "Positive": round(p_pos, 4),
        }

    def predict_image_cnn(
        self, image_bytes: bytes
    ) -> tuple[str, float, dict[str, float]]:
        try:
            with Image.open(io.BytesIO(image_bytes)) as im:
                im = im.convert("RGB").resize(CNN_IMG_SIZE, Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.float32) / 255.0
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid JPEG/PNG image.",
            ) from exc

        out = self._run_tflite("cnn/cnn_pneumonia.tflite", arr[np.newaxis, ...])
        p_pneu = float(out.ravel()[0])
        p_norm = 1.0 - p_pneu
        label = "PNEUMONIA" if p_pneu >= 0.5 else "NORMAL"
        confidence = p_pneu if label == "PNEUMONIA" else p_norm
        return label, round(confidence, 4), {
            "NORMAL": round(p_norm, 4),
            "PNEUMONIA": round(p_pneu, 4),
        }

    def predict_sequence_rnn(
        self, sequence: list[float]
    ) -> tuple[str, float, dict[str, float]]:
        arr = np.asarray(sequence, dtype=np.float32)
        std = float(np.std(arr))
        if std < 1e-6:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="ECG sequence has zero variance and cannot be classified.",
            )
        norm = (arr - float(np.mean(arr))) / std
        probs = self._run_tflite(
            "rnn/rnn_ecg.tflite", norm[np.newaxis, :, np.newaxis]
        )[0]
        pred_idx = int(np.argmax(probs))
        label = RNN_LABELS[pred_idx]
        confidence = float(probs[pred_idx])
        prob_map = {cls: round(float(probs[i]), 4) for i, cls in enumerate(RNN_LABELS)}
        return label, round(confidence, 4), prob_map

    def load_all_metrics(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        files = {
            "tabular_ml": self.artifacts_dir / "tabular" / "ml_metrics.json",
            "tabular_ann": self.artifacts_dir / "tabular" / "ann_metrics.json",
            "image_cnn": self.artifacts_dir / "cnn" / "cnn_metrics.json",
            "sequence_rnn": self.artifacts_dir / "rnn" / "rnn_metrics.json",
        }
        for key, path in files.items():
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    metrics[key] = json.load(f)
            else:
                metrics[key] = None
        return metrics


registry = ModelRegistry(settings.ARTIFACTS_DIR)

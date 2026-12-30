"""Train and evaluate an Artificial Neural Network (ANN/MLP) on UCI Early Stage Diabetes data.

Uses the exact same train/val/test split and preprocessor as `train_ml.py`
so all 5 classical ML models and the ANN are directly comparable.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

if sys.platform == "win32":
    import ctypes
    for _dll in ("msvcp140.dll", "msvcp140_1.dll"):
        _p = Path(sys.prefix) / _dll
        if _p.exists():
            ctypes.WinDLL(str(_p))

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from training.tabular_ml.train_ml import (  # noqa: E402
    ARTIFACTS_DIR,
    RANDOM_STATE,
    build_preprocessor,
    load_and_split_diabetes,
)


def set_seeds(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_ann(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="diabetes_ann",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seeds()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, eda = load_and_split_diabetes()
    preprocessor_path = ARTIFACTS_DIR / "preprocessor.joblib"
    if preprocessor_path.exists():
        preprocessor = joblib.load(preprocessor_path)
        X_train_proc = preprocessor.transform(X_train)
    else:
        preprocessor = build_preprocessor()
        X_train_proc = preprocessor.fit_transform(X_train)
        joblib.dump(preprocessor, preprocessor_path)

    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    model = build_ann(X_train_proc.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_proc,
        y_train,
        validation_data=(X_val_proc, y_val),
        epochs=80,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1,
    )

    y_prob = model.predict(X_test_proc, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model_name": "ann_mlp",
        "task_type": "tabular_ann",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "labels": ["Negative", "Positive"],
        "epochs_trained": len(history.history["loss"]),
        "history": {
            "loss": [round(float(v), 4) for v in history.history["loss"]],
            "val_loss": [round(float(v), 4) for v in history.history["val_loss"]],
            "accuracy": [round(float(v), 4) for v in history.history["accuracy"]],
            "val_accuracy": [round(float(v), 4) for v in history.history["val_accuracy"]],
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eda": eda,
    }

    model.save(ARTIFACTS_DIR / "ann_diabetes.keras")
    with open(ARTIFACTS_DIR / "ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[ann_mlp] test acc={metrics['accuracy']:.4f} "
        f"f1={metrics['f1_score']:.4f} auc={metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()

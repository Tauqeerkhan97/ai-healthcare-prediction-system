"""Train and evaluate a SimpleRNN on MIT-BIH Arrhythmia ECG beat windows.

Key safeguards:
- Splits strictly by patient/record ID (inter-patient split) so beats from the
  same patient never appear in both train and validation/test sets.
- Records 201 and 202 (same subject) are grouped together.
- Uses `tf.keras.layers.SimpleRNN` explicitly as required.
- Normalizes each 180-sample beat window independently (zero mean, unit std)
  so no global test-set statistics leak into training or inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

if sys.platform == "win32":
    import ctypes
    for _dll in ("msvcp140.dll", "msvcp140_1.dll"):
        _p = Path(sys.prefix) / _dll
        if _p.exists():
            ctypes.WinDLL(str(_p))

import numpy as np
import tensorflow as tf
import wfdb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "datasets" / "mitdb"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "rnn"

WINDOW_SIZE = 180
HALF_WIN = WINDOW_SIZE // 2
RANDOM_STATE = 42

# AAMI 3-class mapping (Normal, Supraventricular, Ventricular)
SYMBOL_TO_CLASS = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,  # Normal
    "A": 1, "a": 1, "J": 1, "S": 1,          # Supraventricular ectopic
    "V": 2, "E": 2,                          # Ventricular ectopic
}
CLASS_NAMES = ["Normal (N)", "Supraventricular (S)", "Ventricular (V)"]

# Inter-patient record splits (disjoint patients)
TRAIN_RECORDS = [
    "101", "106", "108", "109", "112", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215",
    "220", "223", "230",
]
VAL_RECORDS = ["100", "103", "111", "113", "210", "212", "213", "214"]
TEST_RECORDS = ["105", "121", "219", "221", "222", "228", "231", "232", "233", "234"]


def extract_beats_from_records(
    records: list[str],
    max_beats_per_record: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    used_records: list[str] = []

    for rec in records:
        hea_path = DATA_DIR / f"{rec}.hea"
        if not hea_path.exists():
            continue

        record = wfdb.rdrecord(str(DATA_DIR / rec))
        ann = wfdb.rdann(str(DATA_DIR / rec), "atr")
        signal = record.p_signal[:, 0]  # Lead MLII / primary channel

        rec_beats = 0
        for sample_idx, sym in zip(ann.sample, ann.symbol):
            if sym not in SYMBOL_TO_CLASS:
                continue
            start = sample_idx - HALF_WIN
            end = sample_idx + HALF_WIN
            if start < 0 or end > len(signal):
                continue

            window = signal[start:end].astype(np.float32)
            std = float(np.std(window))
            if std < 1e-6:
                continue
            window = (window - float(np.mean(window))) / std

            X_list.append(window)
            y_list.append(SYMBOL_TO_CLASS[sym])
            rec_beats += 1
            if max_beats_per_record is not None and rec_beats >= max_beats_per_record:
                break

        if rec_beats > 0:
            used_records.append(rec)

    if not X_list:
        return np.empty((0, WINDOW_SIZE, 1), dtype=np.float32), np.empty((0,), dtype=np.int32), []

    X = np.array(X_list, dtype=np.float32)[..., np.newaxis]
    y = np.array(y_list, dtype=np.int32)
    return X, y, used_records


def build_simple_rnn(num_classes: int = len(CLASS_NAMES)) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(WINDOW_SIZE, 1)),
            tf.keras.layers.SimpleRNN(48, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.SimpleRNN(24),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(24, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="ecg_simple_rnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MIT-BIH ECG SimpleRNN.")
    parser.add_argument(
        "--max-beats-per-record",
        type=int,
        default=None,
        help="Optional cap per record for fast CPU demonstration.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, train_recs = extract_beats_from_records(TRAIN_RECORDS, args.max_beats_per_record)
    X_val, y_val, val_recs = extract_beats_from_records(VAL_RECORDS, args.max_beats_per_record)
    X_test, y_test, test_recs = extract_beats_from_records(TEST_RECORDS, args.max_beats_per_record)

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise RuntimeError(
            "Insufficient MIT-BIH records found. Run `python training/download_datasets.py --dataset mitdb` first."
        )

    subset_mode = args.max_beats_per_record is not None or (
        len(train_recs) + len(val_recs) + len(test_recs) < 39
    )

    # Shuffle training beats only
    rng = np.random.default_rng(RANDOM_STATE)
    perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    present_classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present_classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(present_classes, weights)}

    model = build_simple_rnn(len(CLASS_NAMES))
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=1,
    )

    y_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    try:
        roc_auc = round(float(roc_auc_score(y_test, y_probs, multi_class="ovr", average="macro")), 4)
    except ValueError:
        roc_auc = None

    metrics = {
        "model_name": "simple_rnn_ecg",
        "task_type": "sequence_rnn",
        "architecture": "SimpleRNN(48) -> SimpleRNN(24) -> Dense(24) -> Softmax(3)",
        "dataset": "MIT-BIH Arrhythmia Database (PhysioNet)",
        "subset_mode": subset_mode,
        "window_size": WINDOW_SIZE,
        "split_records": {
            "train": train_recs,
            "val": val_recs,
            "test": test_recs,
        },
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
        "labels": CLASS_NAMES,
        "per_class_metrics": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1_score": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
        "epochs_trained": len(history.history["loss"]),
        "history": {
            "loss": [round(float(v), 4) for v in history.history["loss"]],
            "val_loss": [round(float(v), 4) for v in history.history["val_loss"]],
            "accuracy": [round(float(v), 4) for v in history.history["accuracy"]],
            "val_accuracy": [round(float(v), 4) for v in history.history["val_accuracy"]],
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    model.save(ARTIFACTS_DIR / "rnn_ecg.keras")
    with open(ARTIFACTS_DIR / "rnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save 3 anonymized test-set sample sequences (one per class if available) for demo UI
    samples = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        matches = np.where(y_test == idx)[0]
        if len(matches) > 0:
            seq = X_test[matches[0], :, 0].tolist()
            samples[cls_name] = [round(float(v), 5) for v in seq]
    with open(ARTIFACTS_DIR / "sample_ecg_sequences.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(
        f"[rnn] test acc={metrics['accuracy']:.4f} macro_f1={metrics['f1_score']:.4f} "
        f"weighted_f1={metrics['weighted_f1']:.4f} subset_mode={subset_mode}"
    )


if __name__ == "__main__":
    main()

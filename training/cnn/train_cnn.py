"""Train and evaluate a CNN on Chest X-Ray (Pneumonia) images.

Key safeguards:
- Extracts patient/series IDs from filenames and performs group-aware splitting
  so no patient appears in both training and validation/test sets.
- Data augmentation is applied strictly to the training set.
- Supports `--subset-size` for fast CPU demonstration, clearly labeling
  `subset_mode: true` in the saved metrics JSON.
"""

from __future__ import annotations

import argparse
import json
import re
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
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "datasets" / "chest_xray"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "cnn"

IMG_SIZE = (128, 128)
RANDOM_STATE = 42
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def extract_patient_id(filepath: Path) -> str:
    stem = filepath.stem
    m = re.match(r"^(person\d+)_", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    m = re.match(r"^((?:NORMAL2-)?IM-\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return stem.lower()


def collect_image_records(data_dir: Path) -> tuple[list[Path], np.ndarray, np.ndarray]:
    paths: list[Path] = []
    labels: list[int] = []
    groups: list[str] = []

    for split_dir in ("train", "val", "test"):
        for label_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / split_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.glob("*")):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    paths.append(img_path)
                    labels.append(label_idx)
                    groups.append(extract_patient_id(img_path))

    if not paths:
        raise FileNotFoundError(
            f"No chest X-ray images found under {data_dir}. Run `python training/download_datasets.py --dataset chest_xray`."
        )
    return paths, np.array(labels, dtype=np.int32), np.array(groups)


def load_images(paths: list[Path]) -> np.ndarray:
    arr = np.empty((len(paths), IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
            arr[i] = np.asarray(im, dtype=np.float32) / 255.0
    return arr


def build_cnn() -> tf.keras.Model:
    aug = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="train_augmentation",
    )

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = aug(inputs)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="chest_xray_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Chest X-Ray CNN.")
    parser.add_argument("--subset-size", type=int, default=None, help="Optional max total images for fast CPU run.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    paths, labels, groups = collect_image_records(DATA_DIR)

    # Optional stratified group subset for fast CPU demonstration
    subset_mode = False
    if args.subset_size is not None and args.subset_size < len(paths):
        subset_mode = True
        rng = np.random.default_rng(RANDOM_STATE)
        # Sample balanced groups
        unique_groups = np.unique(groups)
        rng.shuffle(unique_groups)
        selected_idx: list[int] = []
        for g in unique_groups:
            g_idx = np.where(groups == g)[0].tolist()
            selected_idx.extend(g_idx)
            if len(selected_idx) >= args.subset_size:
                break
        selected_idx = selected_idx[: args.subset_size]
        paths = [paths[i] for i in selected_idx]
        labels = labels[selected_idx]
        groups = groups[selected_idx]

    # Group-aware split: 5 folds -> 1 fold test (20%), 1 fold val (20%), 3 folds train (60%)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(sgkf.split(paths, labels, groups))
    test_idx = folds[0][1]
    val_idx = folds[1][1]
    train_idx = np.concatenate([folds[2][1], folds[3][1], folds[4][1]])

    # Verify zero patient overlap
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Patient leakage in train/test!"
    assert set(groups[train_idx]).isdisjoint(set(groups[val_idx])), "Patient leakage in train/val!"
    assert set(groups[val_idx]).isdisjoint(set(groups[test_idx])), "Patient leakage in val/test!"

    print(
        f"[cnn] Split sizes (patient-grouped): train={len(train_idx)}, "
        f"val={len(val_idx)}, test={len(test_idx)} (subset_mode={subset_mode})"
    )

    X_train = load_images([paths[i] for i in train_idx])
    y_train = labels[train_idx]
    X_val = load_images([paths[i] for i in val_idx])
    y_val = labels[val_idx]
    X_test = load_images([paths[i] for i in test_idx])
    y_test = labels[test_idx]

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    model = build_cnn()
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

    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    metrics = {
        "model_name": "cnn_chest_xray",
        "task_type": "image_cnn",
        "dataset": "Chest X-Ray Images (Pneumonia) - Kermany et al.",
        "subset_mode": subset_mode,
        "total_images_used": len(paths),
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "unique_patients": {
            "train": int(len(set(groups[train_idx]))),
            "val": int(len(set(groups[val_idx]))),
            "test": int(len(set(groups[test_idx]))),
        },
        "input_shape": [IMG_SIZE[0], IMG_SIZE[1], 3],
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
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

    model.save(ARTIFACTS_DIR / "cnn_pneumonia.keras")
    with open(ARTIFACTS_DIR / "cnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[cnn] test acc={metrics['accuracy']:.4f} f1={metrics['f1_score']:.4f} "
        f"auc={metrics['roc_auc']:.4f} subset_mode={subset_mode}"
    )


if __name__ == "__main__":
    main()

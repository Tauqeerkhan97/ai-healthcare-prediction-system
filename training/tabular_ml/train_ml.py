"""Train, tune, and evaluate 5 classical ML models on the UCI Early Stage Diabetes dataset.

Models:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. K-Nearest Neighbors (KNN)

All preprocessing is fitted strictly on the training split to prevent data leakage.
The held-out test split is evaluated only once after hyperparameter tuning.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "datasets" / "diabetes" / "diabetes_data_upload.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "tabular"

BINARY_SYMPTOM_COLS = [
    "Polyuria",
    "Polydipsia",
    "sudden weight loss",
    "weakness",
    "Polyphagia",
    "Genital thrush",
    "visual blurring",
    "Itching",
    "Irritability",
    "delayed healing",
    "partial paresis",
    "muscle stiffness",
    "Alopecia",
    "Obesity",
]
FEATURE_COLS = ["Age", "Gender", *BINARY_SYMPTOM_COLS]
TARGET_COL = "class"
RANDOM_STATE = 42


def load_and_split_diabetes() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict
]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python training/download_datasets.py --dataset diabetes` first."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]

    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    X = df[FEATURE_COLS].copy()
    y = (df[TARGET_COL].str.strip().str.lower() == "positive").astype(int).to_numpy()

    # 70% train, 15% val, 15% test (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    eda_summary = {
        "dataset": "UCI Early Stage Diabetes Risk Prediction",
        "dataset_version": "1.0",
        "total_rows": int(len(df)),
        "missing_values": missing_count,
        "duplicate_rows_in_raw": duplicate_count,
        "class_balance": {
            "Negative (0)": int((y == 0).sum()),
            "Positive (1)": int((y == 1).sum()),
        },
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "random_state": RANDOM_STATE,
    }
    return X_train, X_val, X_test, y_train, y_val, y_test, eda_summary


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["Age"]),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                ["Gender", *BINARY_SYMPTOM_COLS],
            ),
        ]
    )


def evaluate_binary_model(model, X_test_proc: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test_proc)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_proc)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test_proc)
        y_prob = 1.0 / (1.0 + np.exp(-scores))
    else:
        y_prob = y_pred.astype(float)

    cm = confusion_matrix(y_test, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm,
        "labels": ["Negative", "Positive"],
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test, eda = load_and_split_diabetes()

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")

    # Combine train + val for 5-fold CV grid search? No — keep val untouched or use CV on train only,
    # then verify on val, then evaluate once on test. Using CV strictly on train keeps val & test clean.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_specs = {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 2, 5]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [50, 100, 200], "max_depth": [4, 8, None]},
        ),
        "svm": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {"C": [0.5, 1.0, 5.0, 10.0], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]},
        ),
        "knn": (
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 9], "metric": ["euclidean", "manhattan"]},
        ),
    }

    results = {}
    for name, (estimator, param_grid) in model_specs.items():
        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )
        grid.fit(X_train_proc, y_train)
        best_model = grid.best_estimator_

        val_metrics = evaluate_binary_model(best_model, X_val_proc, y_val)
        test_metrics = evaluate_binary_model(best_model, X_test_proc, y_test)

        joblib.dump(best_model, ARTIFACTS_DIR / f"{name}.joblib")
        results[name] = {
            "model_name": name,
            "task_type": "tabular_ml",
            "best_params": grid.best_params_,
            "cv_best_f1": round(float(grid.best_score_), 4),
            "val_metrics": val_metrics,
            **test_metrics,
        }
        print(
            f"[{name}] test acc={test_metrics['accuracy']:.4f} "
            f"f1={test_metrics['f1_score']:.4f} auc={test_metrics['roc_auc']:.4f} "
            f"params={grid.best_params_}"
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eda": eda,
        "feature_names": list(preprocessor.get_feature_names_out()),
        "models": results,
    }
    with open(ARTIFACTS_DIR / "ml_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved ML models and metrics to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

"""Streamlit Dashboard for AI-Powered Intelligent Healthcare Prediction System.

Communicates strictly with the FastAPI backend over HTTP.
Contains zero model training or inference logic.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def _get_api_base_url() -> str:
    env_url = os.getenv("API_BASE_URL")
    if env_url:
        return env_url.rstrip("/")

    secrets_paths = [
        Path.cwd() / ".streamlit" / "secrets.toml",
        Path.home() / ".streamlit" / "secrets.toml",
    ]
    if any(p.exists() for p in secrets_paths):
        try:
            if "API_BASE_URL" in st.secrets:
                return str(st.secrets["API_BASE_URL"]).rstrip("/")
        except Exception:
            pass

    return "http://localhost:8000"


API_BASE_URL = _get_api_base_url()

st.set_page_config(
    page_title="AI Healthcare Prediction System",
    page_icon="🩺",
    layout="wide",
)

SYMPTOM_FIELDS = [
    ("polyuria", "Polyuria (frequent urination)"),
    ("polydipsia", "Polydipsia (excessive thirst)"),
    ("sudden_weight_loss", "Sudden weight loss"),
    ("weakness", "Weakness"),
    ("polyphagia", "Polyphagia (excessive hunger)"),
    ("genital_thrush", "Genital thrush"),
    ("visual_blurring", "Visual blurring"),
    ("itching", "Itching"),
    ("irritability", "Irritability"),
    ("delayed_healing", "Delayed healing"),
    ("partial_paresis", "Partial paresis"),
    ("muscle_stiffness", "Muscle stiffness"),
    ("alopecia", "Alopecia (hair loss)"),
    ("obesity", "Obesity"),
]

ML_MODELS = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
    "Support Vector Machine (SVM)": "svm",
    "K-Nearest Neighbors (KNN)": "knn",
}


def init_session_state() -> None:
    if "token" not in st.session_state:
        st.session_state.token = None
    if "user_email" not in st.session_state:
        st.session_state.user_email = None
    if "page" not in st.session_state:
        st.session_state.page = "Home"


def auth_headers() -> dict[str, str]:
    if st.session_state.token:
        return {"Authorization": f"Bearer {st.session_state.token}"}
    return {}


def api_request(method: str, path: str, **kwargs) -> tuple[int, Any]:
    url = f"{API_BASE_URL}{path}"
    headers = kwargs.pop("headers", {})
    headers.update(auth_headers())
    try:
        resp = requests.request(method, url, headers=headers, timeout=30, **kwargs)
        try:
            data = resp.json()
        except ValueError:
            data = {"detail": resp.text}
        return resp.status_code, data
    except requests.RequestException as exc:
        return 0, {"detail": f"Cannot reach backend API at {API_BASE_URL}: {exc}"}


def require_login_banner() -> bool:
    if not st.session_state.token:
        st.warning("Please log in on the **Register / Login** page to run predictions and view your history.")
        return False
    return True


def render_diabetes_form(key_prefix: str) -> dict[str, Any]:
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=45, key=f"{key_prefix}_age")
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"], key=f"{key_prefix}_gender")

    st.markdown("**Clinical Symptoms (Yes / No)**")
    cols = st.columns(3)
    symptoms: dict[str, str] = {}
    for idx, (field, label) in enumerate(SYMPTOM_FIELDS):
        with cols[idx % 3]:
            val = st.selectbox(label, ["No", "Yes"], key=f"{key_prefix}_{field}")
            symptoms[field] = val

    return {"age": int(age), "gender": gender, **symptoms}


def show_prediction_result(data: dict[str, Any]) -> None:
    st.success(
        f"**Predicted Class:** `{data['predicted_label']}`  |  "
        f"**Confidence:** `{data['confidence'] * 100:.2f}%`  |  "
        f"**Model:** `{data['model_name']}`"
    )
    probs = data.get("probabilities", {})
    if probs:
        prob_df = pd.DataFrame(
            {"Class": list(probs.keys()), "Probability": list(probs.values())}
        )
        fig = px.bar(
            prob_df,
            x="Class",
            y="Probability",
            range_y=[0, 1],
            title="Class Probabilities",
            text_auto=".3f",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.info(data.get("disclaimer", "Educational use only — not intended for medical diagnosis."))


def page_home() -> None:
    st.title("🩺 AI-Powered Intelligent Healthcare Prediction System")
    st.caption("BS Artificial Intelligence — Semester Project Prototype (Educational Use Only)")

    st.warning(
        "**Medical Disclaimer:** This application is an academic prototype demonstrating "
        "Machine Learning, Deep Learning, FastAPI, and PostgreSQL integration. It is **not** "
        "a medical diagnostic tool and must not be used for clinical decisions."
    )

    status_code, health = api_request("GET", "/health")
    if status_code == 200:
        st.success(f"Backend API Status: Online (`{API_BASE_URL}`)")
    else:
        st.error(f"Backend API Status: Offline or unreachable (`{health.get('detail')}`)")

    st.subheader("System Modules")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("### 1. Classical ML\n5 algorithms on UCI Early Stage Diabetes data.")
        if st.button("Open ML Prediction", use_container_width=True):
            st.session_state.page = "ML Prediction"
            st.rerun()
    with c2:
        st.markdown("### 2. ANN (Tabular)\nKeras MLP on the same diabetes split for comparison.")
        if st.button("Open ANN Prediction", use_container_width=True):
            st.session_state.page = "ANN Prediction"
            st.rerun()
    with c3:
        st.markdown("### 3. CNN (X-Ray)\nChest X-Ray Pneumonia image classification.")
        if st.button("Open CNN Classification", use_container_width=True):
            st.session_state.page = "CNN Classification"
            st.rerun()
    with c4:
        st.markdown("### 4. SimpleRNN (ECG)\nMIT-BIH Arrhythmia heartbeat sequence classification.")
        if st.button("Open RNN Prediction", use_container_width=True):
            st.session_state.page = "RNN Prediction"
            st.rerun()


def page_auth() -> None:
    st.title("🔐 Register / Login")
    if st.session_state.token:
        st.success(f"Signed in as **{st.session_state.user_email}**")
        if st.button("Logout", type="primary"):
            st.session_state.token = None
            st.session_state.user_email = None
            st.rerun()
        return

    tab_login, tab_reg = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            if submitted:
                if "@" not in email or not password:
                    st.error("Please enter a valid email and password.")
                else:
                    code, data = api_request(
                        "POST", "/auth/login", json={"email": email, "password": password}
                    )
                    if code == 200:
                        st.session_state.token = data["access_token"]
                        st.session_state.user_email = data["email"]
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error(data.get("detail", "Login failed."))

    with tab_reg:
        with st.form("register_form"):
            reg_email = st.text_input("Email")
            reg_pass = st.text_input("Password (min 8 chars)", type="password")
            reg_pass2 = st.text_input("Confirm Password", type="password")
            submitted = st.form_submit_button("Create Account")
            if submitted:
                if "@" not in reg_email:
                    st.error("Please enter a valid email address.")
                elif len(reg_pass) < 8:
                    st.error("Password must be at least 8 characters long.")
                elif reg_pass != reg_pass2:
                    st.error("Passwords do not match.")
                else:
                    code, data = api_request(
                        "POST",
                        "/auth/register",
                        json={"email": reg_email, "password": reg_pass},
                    )
                    if code == 201:
                        st.success("Account created! Please switch to the Login tab to sign in.")
                    else:
                        st.error(data.get("detail", "Registration failed."))


def page_ml_prediction() -> None:
    st.title("📊 Classical ML Prediction (Diabetes Risk)")
    if not require_login_banner():
        return

    model_label = st.selectbox("Select Classical ML Model", list(ML_MODELS.keys()))
    model_name = ML_MODELS[model_label]

    with st.form("ml_form"):
        features = render_diabetes_form("ml")
        submitted = st.form_submit_button("Run ML Prediction", type="primary")
        if submitted:
            code, data = api_request(
                "POST",
                "/predict/tabular/ml",
                json={"model_name": model_name, "features": features},
            )
            if code == 200:
                show_prediction_result(data)
            else:
                st.error(data.get("detail", "Prediction failed."))


def page_ann_prediction() -> None:
    st.title("🧠 ANN Prediction (Diabetes Risk)")
    if not require_login_banner():
        return

    with st.form("ann_form"):
        features = render_diabetes_form("ann")
        submitted = st.form_submit_button("Run ANN Prediction", type="primary")
        if submitted:
            code, data = api_request(
                "POST",
                "/predict/tabular/ann",
                json={"features": features},
            )
            if code == 200:
                show_prediction_result(data)
            else:
                st.error(data.get("detail", "Prediction failed."))


def page_cnn_prediction() -> None:
    st.title("🩻 CNN Classification (Chest X-Ray Pneumonia)")
    if not require_login_banner():
        return

    uploaded = st.file_uploader(
        "Upload a Chest X-Ray image (JPEG or PNG, max 5 MB)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is not None:
        st.image(uploaded, caption="Uploaded X-Ray Preview", width=300)
        if st.button("Classify X-Ray", type="primary"):
            files = {
                "file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")
            }
            code, data = api_request("POST", "/predict/image/cnn", files=files)
            if code == 200:
                show_prediction_result(data)
            else:
                st.error(data.get("detail", "Classification failed."))


def page_rnn_prediction() -> None:
    st.title("📈 SimpleRNN Prediction (MIT-BIH ECG Sequence)")
    if not require_login_banner():
        return

    st.markdown("Submit a **180-sample** heartbeat ECG sequence (Lead MLII).")
    _, samples = api_request("GET", "/models/sample-ecg")

    seq_values: list[float] | None = None
    input_mode = st.radio(
        "Input Method",
        ["Load Sample Test ECG Beat", "Paste Comma-Separated Values", "Upload CSV/TXT"],
        horizontal=True,
    )

    if input_mode == "Load Sample Test ECG Beat":
        if samples:
            chosen = st.selectbox("Choose anonymized test-set sample", list(samples.keys()))
            seq_values = samples[chosen]
        else:
            st.warning("No sample ECG sequences found from backend.")
    elif input_mode == "Paste Comma-Separated Values":
        raw = st.text_area("Paste 180 numeric values separated by commas")
        if raw.strip():
            try:
                seq_values = [float(x.strip()) for x in raw.split(",") if x.strip()]
            except ValueError:
                st.error("Invalid numeric format.")
    else:
        up = st.file_uploader("Upload CSV or TXT containing 180 numbers", type=["csv", "txt"])
        if up is not None:
            text = up.read().decode("utf-8", errors="ignore")
            tokens = [t.strip() for t in text.replace("\n", ",").split(",") if t.strip()]
            try:
                seq_values = [float(t) for t in tokens]
            except ValueError:
                st.error("File must contain numeric values only.")

    if seq_values is not None:
        st.caption(f"Loaded sequence length: {len(seq_values)} samples")
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=seq_values, mode="lines", name="ECG Signal"))
        fig.update_layout(title="ECG Beat Window", xaxis_title="Sample", yaxis_title="Normalized Amplitude")
        st.plotly_chart(fig, use_container_width=True)

        if len(seq_values) != 180:
            st.error(f"Expected exactly 180 samples, got {len(seq_values)}.")
        elif st.button("Classify ECG Sequence", type="primary"):
            code, data = api_request(
                "POST", "/predict/sequence/rnn", json={"sequence": seq_values}
            )
            if code == 200:
                show_prediction_result(data)
            else:
                st.error(data.get("detail", "Sequence classification failed."))


def _plot_confusion_matrix(cm: list[list[int]], labels: list[str], title: str) -> None:
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title=title,
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_training_curves(history: dict[str, list[float]], title: str) -> None:
    epochs = list(range(1, len(history["loss"]) + 1))
    c1, c2 = st.columns(2)
    with c1:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines+markers", name="Train Loss"))
        fig_loss.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines+markers", name="Val Loss"))
        fig_loss.update_layout(title=f"{title} — Loss", xaxis_title="Epoch", yaxis_title="Loss")
        st.plotly_chart(fig_loss, use_container_width=True)
    with c2:
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(x=epochs, y=history["accuracy"], mode="lines+markers", name="Train Acc"))
        fig_acc.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"], mode="lines+markers", name="Val Acc"))
        fig_acc.update_layout(title=f"{title} — Accuracy", xaxis_title="Epoch", yaxis_title="Accuracy")
        st.plotly_chart(fig_acc, use_container_width=True)


def page_comparison() -> None:
    st.title("📈 Model Comparison & Evaluation")
    code, metrics = api_request("GET", "/models/metrics")
    if code != 200:
        st.error(metrics.get("detail", "Could not load evaluation metrics."))
        return

    rows = []
    ml_data = metrics.get("tabular_ml")
    if ml_data and "models" in ml_data:
        for name, m in ml_data["models"].items():
            rows.append(
                {
                    "Task": "Diabetes (Tabular)",
                    "Model": name,
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1_score"],
                    "ROC-AUC": m["roc_auc"],
                    "Mode": "Full",
                }
            )

    ann_data = metrics.get("tabular_ann")
    if ann_data:
        rows.append(
            {
                "Task": "Diabetes (Tabular)",
                "Model": ann_data["model_name"],
                "Accuracy": ann_data["accuracy"],
                "Precision": ann_data["precision"],
                "Recall": ann_data["recall"],
                "F1-Score": ann_data["f1_score"],
                "ROC-AUC": ann_data["roc_auc"],
                "Mode": "Full",
            }
        )

    cnn_data = metrics.get("image_cnn")
    if cnn_data:
        rows.append(
            {
                "Task": "Chest X-Ray (Image)",
                "Model": cnn_data["model_name"],
                "Accuracy": cnn_data["accuracy"],
                "Precision": cnn_data["precision"],
                "Recall": cnn_data["recall"],
                "F1-Score": cnn_data["f1_score"],
                "ROC-AUC": cnn_data["roc_auc"],
                "Mode": "Subset" if cnn_data.get("subset_mode") else "Full",
            }
        )

    rnn_data = metrics.get("sequence_rnn")
    if rnn_data:
        rows.append(
            {
                "Task": "MIT-BIH ECG (Sequence)",
                "Model": rnn_data["model_name"],
                "Accuracy": rnn_data["accuracy"],
                "Precision": rnn_data["precision"],
                "Recall": rnn_data["recall"],
                "F1-Score": rnn_data["f1_score"],
                "ROC-AUC": rnn_data.get("roc_auc"),
                "Mode": "Subset" if rnn_data.get("subset_mode") else "Full",
            }
        )

    if not rows:
        st.warning("No trained model metrics found yet.")
        return

    df = pd.DataFrame(rows)
    st.subheader("Held-Out Test Set Metrics")
    st.dataframe(df, use_container_width=True)

    tab_df = df[df["Task"] == "Diabetes (Tabular)"]
    if not tab_df.empty:
        fig = px.bar(
            tab_df.melt(id_vars=["Model"], value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]),
            x="Model",
            y="value",
            color="variable",
            barmode="group",
            title="Classical ML vs ANN — UCI Diabetes Test Set",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion Matrices")
    cm_items = []
    if ml_data and "models" in ml_data:
        for name, m in ml_data["models"].items():
            cm_items.append((name, m["confusion_matrix"], m["labels"]))
    if ann_data:
        cm_items.append((ann_data["model_name"], ann_data["confusion_matrix"], ann_data["labels"]))
    if cnn_data:
        cm_items.append((cnn_data["model_name"], cnn_data["confusion_matrix"], cnn_data["labels"]))
    if rnn_data:
        cm_items.append((rnn_data["model_name"], rnn_data["confusion_matrix"], rnn_data["labels"]))

    for i in range(0, len(cm_items), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j < len(cm_items):
                title, cm, labels = cm_items[i + j]
                with cols[j]:
                    _plot_confusion_matrix(cm, labels, title)

    st.subheader("Deep Learning Training Curves")
    for dl_name, dl_obj in [("ANN (Diabetes)", ann_data), ("CNN (Chest X-Ray)", cnn_data), ("SimpleRNN (MIT-BIH ECG)", rnn_data)]:
        if dl_obj and "history" in dl_obj:
            _plot_training_curves(dl_obj["history"], dl_name)


def page_history() -> None:
    st.title("🗂️ Prediction History")
    if not require_login_banner():
        return

    code, rows = api_request("GET", "/predictions")
    if code != 200:
        st.error(rows.get("detail", "Could not fetch prediction history."))
        return
    if not rows:
        st.info("No predictions recorded yet.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df[["id", "task_type", "model_name", "predicted_label", "confidence", "created_at"]], use_container_width=True)

    selected_id = st.selectbox("Inspect Prediction ID", [r["id"] for r in rows])
    if selected_id:
        d_code, detail = api_request("GET", f"/predictions/{selected_id}")
        if d_code == 200:
            st.json(detail)
        else:
            st.error(detail.get("detail", "Could not load prediction details."))


def page_about() -> None:
    st.title("ℹ️ About This Project")
    st.markdown(
        """
### AI-Powered Intelligent Healthcare Prediction System
An integrated educational prototype combining **Classical Machine Learning**, **Deep Learning (ANN, CNN, SimpleRNN)**, **FastAPI**, **PostgreSQL (SQLModel)**, and **Streamlit**.

#### Datasets & Licenses
1. **UCI Early Stage Diabetes Risk Prediction Dataset** (CC BY 4.0) — 520 tabular instances, 16 features. Used for all 5 classical ML models and the ANN so comparisons are fair.
2. **Chest X-Ray Images (Pneumonia)** (Kermany et al., CC BY 4.0) — Pediatric chest radiographs split by patient ID to prevent leakage. Used for CNN classification.
3. **MIT-BIH Arrhythmia Database** (PhysioNet, ODC-By 1.0) — 360 Hz ECG recordings split strictly by patient/record ID. Used for SimpleRNN sequence classification.

#### Limitations & Ethics
- **Educational prototype only**: not validated for clinical diagnosis or treatment.
- **No raw medical files or PII stored**: uploaded X-rays and ECG sequences are processed in memory and discarded; only non-identifying prediction metadata is persisted.
"""
    )


def main() -> None:
    init_session_state()

    pages = [
        "Home",
        "Register / Login",
        "ML Prediction",
        "ANN Prediction",
        "CNN Classification",
        "RNN Prediction",
        "Model Comparison",
        "History",
        "About",
    ]
    with st.sidebar:
        st.title("Navigation")
        if st.session_state.user_email:
            st.success(f"Logged in: {st.session_state.user_email}")
        else:
            st.info("Not logged in")

        choice = st.radio("Go to", pages, index=pages.index(st.session_state.page))
        if choice != st.session_state.page:
            st.session_state.page = choice
            st.rerun()

    dispatch = {
        "Home": page_home,
        "Register / Login": page_auth,
        "ML Prediction": page_ml_prediction,
        "ANN Prediction": page_ann_prediction,
        "CNN Classification": page_cnn_prediction,
        "RNN Prediction": page_rnn_prediction,
        "Model Comparison": page_comparison,
        "History": page_history,
        "About": page_about,
    }
    dispatch[st.session_state.page]()


if __name__ == "__main__":
    main()

# Project Presentation Guide — AI-Powered Intelligent Healthcare Prediction System

> Academic prototype — not intended for real-world medical diagnosis.

## Slide 1: Introduction & Problem Statement
- **Problem**: Students often train ML and DL models in isolated notebooks without demonstrating how trained models integrate into a secure, persistent, full-stack application.
- **Solution**: An end-to-end educational platform combining 5 classical ML algorithms, 3 Deep Learning architectures (ANN, CNN, SimpleRNN), a FastAPI REST backend, PostgreSQL persistence, and a Streamlit dashboard.

## Slide 2: System Architecture
- **Frontend**: Streamlit (9 screens, HTTP-only communication, zero model logic).
- **Backend**: FastAPI + Pydantic v2 validation + Argon2 password hashing + JWT authentication.
- **Database**: PostgreSQL 16 + SQLModel (`users`, `predictions`, `model_runs`).
- **ML/DL Services**: Lazy-loaded scikit-learn (`.joblib`) and Keras (`.keras`) artifacts.
- **Deployment**: Docker Compose (`db`, `backend`, `frontend`) + Windows native virtual environment support.

## Slide 3: Why Three Different Datasets for DL?
- **ANN/MLP** → Tabular data (`UCI Early Stage Diabetes`, 520 rows, 16 features). Directly compared against Logistic Regression, Decision Tree, Random Forest, SVM, and KNN on the exact same split.
- **CNN** → Spatial image data (`Chest X-Ray Pneumonia`, Kermany et al.).
- **SimpleRNN** → Sequential time-series data (`MIT-BIH Arrhythmia ECG`, 180-sample heartbeat windows).

## Slide 4: Data Leakage Prevention & Ethics
- **Tabular**: Stratified 70/15/15 split; `StandardScaler` & `OneHotEncoder` fitted strictly on training data.
- **Chest X-Ray**: Group-aware splitting; augmentation applied only during training.
- **MIT-BIH ECG**: Strict inter-patient record splitting (patients in test set are never seen during training/validation).
- **Privacy**: No raw medical images or identifiable patient records are stored; only non-identifying prediction metadata is saved.

## Slide 5: Live Demo Walkthrough
1. Open `http://localhost:8501` → Register & Login (show JWT auth & Argon2 hashing).
2. Run **ML Prediction** (e.g., Random Forest) and **ANN Prediction** on identical symptoms.
3. Upload a **Chest X-Ray** image on **CNN Classification** and inspect confidence.
4. Load an anonymized **MIT-BIH ECG** test beat on **RNN Prediction** and inspect waveform + predicted class.
5. Open **Model Comparison** to show held-out test metrics, confusion matrices, and DL loss/accuracy curves.
6. Open **History** and **Swagger UI** (`http://127.0.0.1:8000/docs`) to verify persistence and user isolation.

## Slide 6: Conclusion & Future Work
- **Summary**: Delivers an integrated educational healthcare AI prototype with real trained models, honest evaluation metrics, and full-stack persistence.
- **Future Work**: Full-dataset GPU training for CNN/RNN, calibration curves, and Grad-CAM explainability overlays.

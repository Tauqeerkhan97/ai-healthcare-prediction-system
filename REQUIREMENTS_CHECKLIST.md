# Requirements Checklist — AI-Powered Intelligent Healthcare Prediction System

> Educational academic prototype only — not intended for real-world medical diagnosis, treatment, prescriptions, or emergency guidance.

## 1. Functional Modules & Features
- [ ] **Authentication (JWT + Argon2)**:
  - [ ] User registration (`POST /auth/register`) with email validation and password strength checks.
  - [ ] User login (`POST /auth/login`) issuing JWT access token.
  - [ ] Passwords hashed with Argon2 (never stored in plaintext).
  - [ ] Protected prediction and history routes; each user sees only their own prediction history.
- [ ] **Classical Machine Learning (UCI Early Stage Diabetes Risk Prediction)**:
  - [ ] Train, tune, and compare 5 models: Logistic Regression, Decision Tree, Random Forest, SVM, KNN.
  - [ ] Preprocessing pipeline (encoding categories, scaling numeric features) fitted **only on training data**; stratified split; held-out test set untouched until final evaluation.
  - [ ] Endpoint: `POST /predict/tabular/ml` accepting symptoms + model selection.
- [ ] **Deep Learning — ANN (UCI Early Stage Diabetes Risk Prediction)**:
  - [ ] Train ANN/MLP on the exact same diabetes split and preprocessing pipeline for fair comparison with the 5 ML models.
  - [ ] Endpoint: `POST /predict/tabular/ann`.
- [ ] **Deep Learning — CNN (Chest X-Ray Pneumonia)**:
  - [ ] Train CNN on Chest X-Ray (Pneumonia) images.
  - [ ] Split by patient/source where IDs exist to prevent data leakage; augmentation only on training data.
  - [ ] Endpoint: `POST /predict/image/cnn` validating file type/size, safe server-side handling (no raw medical file persistence).
- [ ] **Deep Learning — RNN (MIT-BIH Arrhythmia ECG)**:
  - [ ] Train a **SimpleRNN** (explicitly using `SimpleRNN` layer, per DOCX Section 4.2 note) on MIT-BIH ECG sequence segments.
  - [ ] Segment signals into fixed-length windows, normalize, map labels carefully, and split by patient/record to prevent leakage.
  - [ ] Endpoint: `POST /predict/sequence/rnn`.
- [ ] **Evaluation & Visualization**:
  - [ ] For every model: Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC (where suitable; per-class metrics for imbalanced/multiclass data).
  - [ ] Loss and accuracy training curves for ANN, CNN, and SimpleRNN.
  - [ ] Endpoint: `GET /models/metrics` serving real measured evaluation artifacts.
- [ ] **Prediction History & Database (PostgreSQL + SQLModel)**:
  - [ ] `users` table (`id`, `email`, `password_hash`, `created_at`).
  - [ ] `predictions` table (`id`, `user_id`, `task_type`, `model_name`, `predicted_label`, `confidence`, `created_at`, plus non-identifying input summary).
  - [ ] `model_runs` table (`id`, `model_name`, `dataset_version`, `metrics_json`, `created_at`).
  - [ ] Endpoints: `GET /predictions`, `GET /predictions/{prediction_id}`, `GET /health`.

## 2. Frontend Screens (Streamlit)
- [ ] **Home**: Project overview, educational disclaimer, links/navigation to each module.
- [ ] **Register / Login**: Forms with validation, JWT session state, logout.
- [ ] **ML Prediction**: Choose one of the 5 ML models, enter symptoms, view predicted label, probabilities, confidence, and disclaimer.
- [ ] **ANN Prediction**: Enter symptoms, view ANN prediction and confidence.
- [ ] **CNN Classification**: Upload Chest X-Ray image, view predicted class and confidence.
- [ ] **RNN Prediction**: Upload/submit ECG sequence, view predicted class and confidence.
- [ ] **Model Comparison**: Metric table (ML + ANN + CNN + RNN), comparison charts, confusion matrices, and DL training curves.
- [ ] **History**: Table of user's past predictions; open a record for details.
- [ ] **About**: Datasets (sources & licenses), methods, architecture, and limitations.
- [ ] Frontend communicates with FastAPI **only over HTTP** (no model logic in Streamlit).

## 3. Non-Functional & Engineering Rules
- [ ] Python 3.11, FastAPI, Uvicorn, PostgreSQL, SQLModel, Pydantic, scikit-learn, TensorFlow/Keras, Streamlit, Pytest, Docker + Docker Compose.
- [ ] Must run on Windows without Docker **and** with Docker Compose.
- [ ] No fake predictions, invented metrics, or empty placeholder files.
- [ ] Secrets kept in `.env` (`.env.example` committed, `.env` git-ignored).
- [ ] Validate all inputs and uploaded files; clean HTTP status codes without exposing stack traces.
- [ ] Do not store identifiable patient data or raw medical files.

## 4. Deliverables
- [ ] Working code (`backend/`, `frontend/`, `training/`).
- [ ] Saved model artifacts (`artifacts/`).
- [ ] Dataset setup guide (sources & licenses).
- [ ] Reproducible notebooks (`notebooks/`).
- [ ] Pytest test suite (`tests/`: model, API, auth, DB, integration).
- [ ] Docker configuration (`Dockerfile`, `docker-compose.yml`).
- [ ] Documentation: `README.md`, `REQUIREMENTS_CHECKLIST.md`, `MACHINE_LEARNING_REPORT.md`, `DEEP_LEARNING_REPORT.md`, `PROJECT_PRESENTATION.md`, and exact Windows run commands.

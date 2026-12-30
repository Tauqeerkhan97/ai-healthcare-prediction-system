# AI-Powered Intelligent Healthcare Prediction System

An integrated educational prototype combining **Classical Machine Learning**, **Deep Learning (ANN, CNN, SimpleRNN)**, **FastAPI**, **PostgreSQL (SQLModel)**, **Streamlit**, **Pytest**, and **Docker Compose**.

> **Disclaimer:** This system is an academic semester project prototype for **educational use only**. It is **not** intended for real-world medical diagnosis, treatment, or clinical decision-making.

---

## Project Structure

```text
healthcare-ai-platform/
├── backend/
│   ├── app/
│   │   ├── api/routes/      # auth, predict, predictions, models
│   │   ├── core/            # config, Argon2 + JWT security
│   │   ├── db/              # SQLModel engine & session
│   │   ├── models/          # SQLModel tables (users, predictions, model_runs)
│   │   ├── schemas/         # Pydantic request/response schemas
│   │   ├── services/        # Lazy-loaded ML/DL inference registry
│   │   └── main.py          # FastAPI entrypoint & /health
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── app.py               # 9-screen Streamlit dashboard (HTTP-only)
│   ├── Dockerfile
│   └── requirements.txt
├── training/
│   ├── download_datasets.py # Automated dataset downloader
│   ├── tabular_ml/train_ml.py
│   ├── ann/train_ann.py
│   ├── cnn/train_cnn.py
│   ├── rnn/train_rnn.py
│   └── requirements.txt
├── notebooks/               # Reproducible Jupyter notebooks
├── artifacts/               # Saved models & measured evaluation JSONs
├── datasets/                # Local raw datasets (git-ignored)
├── tests/                   # Pytest unit, API, auth, DB, and integration tests
├── docker-compose.yml
├── .env.example
├── DATASETS.md
├── REQUIREMENTS_CHECKLIST.md
├── MACHINE_LEARNING_REPORT.md
├── DEEP_LEARNING_REPORT.md
└── PROJECT_PRESENTATION.md
```

---

## Quick Start on Windows (Without Docker)

1. **Create & activate Python 3.11 virtual environment**
   ```powershell
   cd "c:\Users\server\Downloads\donation app\healthcare-ai-platform"
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend\requirements.txt -r frontend\requirements.txt -r training\requirements.txt
   ```

2. **Configure environment**
   ```powershell
   Copy-Item .env.example .env
   # Edit .env: set SECRET_KEY and DATABASE_URL
   # For PostgreSQL 16:
   # DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/healthcare_ai
   # Or for local file-based SQLite testing without PostgreSQL installed:
   # DATABASE_URL=sqlite:///./healthcare_ai_local.db
   ```

3. **Download datasets & train models (optional — pre-trained artifacts are already in `artifacts/`)**
   ```powershell
   python training\download_datasets.py --dataset all
   python training\tabular_ml\train_ml.py
   python training\ann\train_ann.py
   # Full CNN & RNN training (CPU-intensive; use --subset-size / --max-beats-per-record for fast runs):
   python training\cnn\train_cnn.py --epochs 12
   python training\rnn\train_rnn.py --epochs 15
   ```

4. **Start FastAPI Backend**
   ```powershell
   $env:PYTHONPATH = "backend"
   uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
   ```
   Swagger/OpenAPI docs: `http://127.0.0.1:8000/docs`

5. **Start Streamlit Frontend (in a second PowerShell terminal)**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run frontend\app.py --server.port 8501
   ```
   Dashboard URL: `http://localhost:8501`

6. **Run Pytest Suite**
   ```powershell
   pytest -v
   ```

---

## Quick Start with Docker Compose (PostgreSQL 16 + FastAPI + Streamlit)

```powershell
Copy-Item .env.example .env
docker compose up --build
```
- Backend API & Swagger: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`
- PostgreSQL 16: `localhost:5432` (`healthcare_ai`)

---

## API Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `POST` | `/auth/register` | No | Create user account (Argon2 hash) |
| `POST` | `/auth/login` | No | Authenticate and issue JWT |
| `GET` | `/health` | No | Backend health check |
| `POST` | `/predict/tabular/ml` | Yes | Run selected classical ML model |
| `POST` | `/predict/tabular/ann` | Yes | Run ANN/MLP model |
| `POST` | `/predict/image/cnn` | Yes | Upload X-ray & run CNN inference |
| `POST` | `/predict/sequence/rnn` | Yes | Submit 180-sample ECG & run SimpleRNN |
| `GET` | `/predictions` | Yes | List current user's prediction history |
| `GET` | `/predictions/{prediction_id}` | Yes | Get one saved prediction |
| `GET` | `/models/metrics` | No | Retrieve measured evaluation metrics |

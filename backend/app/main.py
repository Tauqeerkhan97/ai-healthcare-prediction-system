"""FastAPI application entrypoint for AI-Powered Intelligent Healthcare Prediction System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, models, predict, predictions
from app.db.session import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AI-Powered Intelligent Healthcare Prediction System",
    description=(
        "Academic prototype demonstrating classical ML, ANN, CNN, and SimpleRNN "
        "models via FastAPI and PostgreSQL. Educational use only — not for medical diagnosis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    return {
        "message": "AI-Powered Intelligent Healthcare Prediction System API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "healthcare-ai-backend"}


app.include_router(auth.router)
app.include_router(predict.router)
app.include_router(predictions.router)
app.include_router(models.router)

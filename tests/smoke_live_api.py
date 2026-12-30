"""Live HTTP smoke test against a running FastAPI server (local or Render).

Usage:
    python tests/smoke_live_api.py http://127.0.0.1:8000
"""

from __future__ import annotations

import io
import json
import sys
import uuid
from pathlib import Path

import httpx
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]

SAMPLE_SYMPTOMS = {
    "age": 48,
    "gender": "Male",
    "polyuria": "Yes",
    "polydipsia": "Yes",
    "sudden_weight_loss": "Yes",
    "weakness": "Yes",
    "polyphagia": "No",
    "genital_thrush": "No",
    "visual_blurring": "Yes",
    "itching": "No",
    "irritability": "No",
    "delayed_healing": "Yes",
    "partial_paresis": "No",
    "muscle_stiffness": "No",
    "alopecia": "No",
    "obesity": "No",
}


def run_smoke(base_url: str) -> None:
    base = base_url.rstrip("/")
    email = f"smoke_{uuid.uuid4().hex[:8]}@example.com"
    password = "SmokeTestPassword123!"

    with httpx.Client(base_url=base, timeout=60.0) as client:
        r = client.get("/health")
        assert r.status_code == 200, f"/health failed: {r.status_code} {r.text}"
        print("[OK] GET /health ->", r.json())

        r = client.post("/auth/register", json={"email": email, "password": password})
        assert r.status_code == 201, f"/auth/register failed: {r.status_code} {r.text}"
        print("[OK] POST /auth/register ->", r.json()["email"])

        r = client.post("/auth/login", json={"email": email, "password": password})
        assert r.status_code == 200, f"/auth/login failed: {r.status_code} {r.text}"
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        print("[OK] POST /auth/login -> JWT issued")

        r = client.post(
            "/predict/tabular/ml",
            headers=headers,
            json={"model_name": "random_forest", "features": SAMPLE_SYMPTOMS},
        )
        assert r.status_code == 200, f"/predict/tabular/ml failed: {r.status_code} {r.text}"
        print("[OK] POST /predict/tabular/ml ->", r.json()["predicted_label"], r.json()["confidence"])

        r = client.post(
            "/predict/tabular/ann",
            headers=headers,
            json={"features": SAMPLE_SYMPTOMS},
        )
        assert r.status_code == 200, f"/predict/tabular/ann failed: {r.status_code} {r.text}"
        print("[OK] POST /predict/tabular/ann ->", r.json()["predicted_label"], r.json()["confidence"])

        buf = io.BytesIO()
        Image.new("RGB", (128, 128), color=(140, 140, 140)).save(buf, format="PNG")
        buf.seek(0)
        r = client.post(
            "/predict/image/cnn",
            headers=headers,
            files={"file": ("xray.png", buf.read(), "image/png")},
        )
        assert r.status_code == 200, f"/predict/image/cnn failed: {r.status_code} {r.text}"
        print("[OK] POST /predict/image/cnn ->", r.json()["predicted_label"], r.json()["confidence"])

        sample_path = ROOT_DIR / "artifacts" / "rnn" / "sample_ecg_sequences.json"
        samples = json.loads(sample_path.read_text(encoding="utf-8"))
        seq = next(iter(samples.values()))
        r = client.post("/predict/sequence/rnn", headers=headers, json={"sequence": seq})
        assert r.status_code == 200, f"/predict/sequence/rnn failed: {r.status_code} {r.text}"
        print("[OK] POST /predict/sequence/rnn ->", r.json()["predicted_label"], r.json()["confidence"])

        r = client.get("/predictions", headers=headers)
        assert r.status_code == 200, f"/predictions failed: {r.status_code} {r.text}"
        hist = r.json()
        assert len(hist) == 4, f"Expected 4 history items, got {len(hist)}"
        print(f"[OK] GET /predictions -> {len(hist)} records")

        r = client.get(f"/predictions/{hist[0]['id']}", headers=headers)
        assert r.status_code == 200, f"/predictions/{{id}} failed: {r.status_code} {r.text}"
        print("[OK] GET /predictions/{id} ->", r.json()["model_name"])

        r = client.get("/models/metrics")
        assert r.status_code == 200, f"/models/metrics failed: {r.status_code} {r.text}"
        print("[OK] GET /models/metrics -> loaded")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    run_smoke(target)

"""API, model inference, validation, and user-scoped history integration tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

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


def _register_and_login(client, email: str, password: str = "Password123!") -> dict[str, str]:
    client.post("/auth/register", json={"email": email, "password": password})
    resp = client.post("/auth/login", json={"email": email, "password": password})
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_metrics_endpoints(client):
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    m = client.get("/models/metrics")
    assert m.status_code == 200
    body = m.json()
    assert "tabular_ml" in body
    assert "tabular_ann" in body
    assert "image_cnn" in body
    assert "sequence_rnn" in body


def test_ml_and_ann_predictions_and_user_isolation(client):
    headers_a = _register_and_login(client, "user_a@test.edu")
    headers_b = _register_and_login(client, "user_b@test.edu")

    # Test all 5 ML models
    for model_name in ("logistic_regression", "decision_tree", "random_forest", "svm", "knn"):
        r = client.post(
            "/predict/tabular/ml",
            headers=headers_a,
            json={"model_name": model_name, "features": SAMPLE_SYMPTOMS},
        )
        assert r.status_code == 200, r.text
        res = r.json()
        assert res["model_name"] == model_name
        assert res["predicted_label"] in ("Positive", "Negative")
        assert 0.0 <= res["confidence"] <= 1.0

    # Test ANN
    r_ann = client.post(
        "/predict/tabular/ann",
        headers=headers_a,
        json={"features": SAMPLE_SYMPTOMS},
    )
    assert r_ann.status_code == 200, r_ann.text
    ann_id = r_ann.json()["id"]

    # User A sees their 6 predictions
    hist_a = client.get("/predictions", headers=headers_a)
    assert hist_a.status_code == 200
    assert len(hist_a.json()) == 6

    # User B sees 0 predictions and cannot access User A's record
    hist_b = client.get("/predictions", headers=headers_b)
    assert hist_b.status_code == 200
    assert len(hist_b.json()) == 0
    assert client.get(f"/predictions/{ann_id}", headers=headers_b).status_code == 404

    # Invalid age -> 422
    bad_symptoms = {**SAMPLE_SYMPTOMS, "age": 250}
    assert (
        client.post(
            "/predict/tabular/ann",
            headers=headers_a,
            json={"features": bad_symptoms},
        ).status_code
        == 422
    )


def test_cnn_image_upload_validation_and_inference(client):
    headers = _register_and_login(client, "cnn_user@test.edu")

    # Invalid file type -> 415
    bad_file = client.post(
        "/predict/image/cnn",
        headers=headers,
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_file.status_code == 415

    # Valid synthetic PNG image -> 200
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(120, 120, 120)).save(buf, format="PNG")
    buf.seek(0)
    ok_resp = client.post(
        "/predict/image/cnn",
        headers=headers,
        files={"file": ("xray.png", buf.read(), "image/png")},
    )
    assert ok_resp.status_code == 200, ok_resp.text
    data = ok_resp.json()
    assert data["predicted_label"] in ("NORMAL", "PNEUMONIA")
    assert 0.0 <= data["confidence"] <= 1.0


def test_rnn_sequence_validation_and_inference(client):
    headers = _register_and_login(client, "rnn_user@test.edu")

    # Wrong length -> 422
    bad_len = client.post(
        "/predict/sequence/rnn",
        headers=headers,
        json={"sequence": [0.1, 0.2, 0.3]},
    )
    assert bad_len.status_code == 422

    # Valid 180-point sequence (use saved test sample if available, else sine wave)
    sample_path = ROOT_DIR / "artifacts" / "rnn" / "sample_ecg_sequences.json"
    if sample_path.exists():
        samples = json.loads(sample_path.read_text(encoding="utf-8"))
        seq = next(iter(samples.values()))
    else:
        import math
        seq = [math.sin(i * 0.1) for i in range(180)]

    ok_resp = client.post(
        "/predict/sequence/rnn",
        headers=headers,
        json={"sequence": seq},
    )
    assert ok_resp.status_code == 200, ok_resp.text
    data = ok_resp.json()
    assert data["predicted_label"] in (
        "Normal (N)",
        "Supraventricular (S)",
        "Ventricular (V)",
    )
    assert 0.0 <= data["confidence"] <= 1.0

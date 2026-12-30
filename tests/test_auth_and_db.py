"""Authentication, Argon2 hashing, JWT, and database ownership tests."""

from __future__ import annotations

from sqlmodel import Session, select

from app.core.security import hash_password, verify_password
from app.models.tables import User


def test_argon2_password_hashing():
    raw = "StrongPass123!"
    hashed = hash_password(raw)
    assert hashed != raw
    assert hashed.startswith("$argon2")
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPass!", hashed) is False


def test_register_login_and_duplicate_conflict(client, session: Session):
    r1 = client.post(
        "/auth/register",
        json={"email": "student@university.edu", "password": "Password123!"},
    )
    assert r1.status_code == 201
    data = r1.json()
    assert data["email"] == "student@university.edu"

    # Password must not be stored in plaintext
    db_user = session.exec(select(User).where(User.email == "student@university.edu")).first()
    assert db_user is not None
    assert db_user.password_hash != "Password123!"

    # Duplicate registration -> 409
    r_dup = client.post(
        "/auth/register",
        json={"email": "student@university.edu", "password": "Password123!"},
    )
    assert r_dup.status_code == 409

    # Wrong password -> 401
    r_bad = client.post(
        "/auth/login",
        json={"email": "student@university.edu", "password": "WrongPassword"},
    )
    assert r_bad.status_code == 401

    # Valid login -> 200 + JWT
    r_ok = client.post(
        "/auth/login",
        json={"email": "student@university.edu", "password": "Password123!"},
    )
    assert r_ok.status_code == 200
    assert "access_token" in r_ok.json()


def test_protected_routes_require_auth(client):
    assert client.get("/predictions").status_code == 401
    assert client.post("/predict/tabular/ann", json={}).status_code == 401
    assert (
        client.get("/predictions", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code
        == 401
    )

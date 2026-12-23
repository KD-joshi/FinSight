"""Tests for auth, tenant scoping, upload validation, rate limiting, and FastAPI routes."""

from __future__ import annotations

import io
import uuid
from types import SimpleNamespace

import jwt
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from finsight.api import auth as auth_mod
from finsight.api.main import RequestIDMiddleware
from finsight.api.rate_limit import RateLimiter
from finsight.api.routes import router as chat_router


def test_derive_session_namespace_and_uuid_validation():
    tid = str(uuid.uuid4())
    assert auth_mod.derive_session_namespace("acme", tid) == f"tenant:acme:{tid}"

    with pytest.raises(HTTPException) as exc:
        auth_mod.derive_session_namespace("acme", "not-a-uuid")
    assert exc.value.status_code == 400

    with pytest.raises(HTTPException) as exc2:
        auth_mod.derive_session_namespace("bad/tenant!", tid)
    assert exc2.value.status_code == 400


def test_sanitize_filename_and_magic_bytes():
    assert auth_mod.sanitize_filename("../../etc/Apple 10-K.pdf") == "Apple_10-K.pdf"
    auth_mod.validate_upload_magic_bytes(".pdf", b"%PDF-1.7 test")
    auth_mod.validate_upload_magic_bytes(".xlsx", b"PK\x03\x04zipdata")
    auth_mod.validate_upload_magic_bytes(".csv", b"col1,col2\n1,2\n")

    with pytest.raises(HTTPException):
        auth_mod.validate_upload_magic_bytes(".pdf", b"not a pdf")
    with pytest.raises(HTTPException):
        auth_mod.validate_upload_magic_bytes(".xlsx", b"not a zip")
    with pytest.raises(HTTPException):
        auth_mod.validate_upload_magic_bytes(".csv", b"bad\x00binary")
    with pytest.raises(HTTPException):
        auth_mod.validate_upload_magic_bytes(".exe", b"MZ")


def test_rate_limiter_blocks_over_limit():
    limiter = RateLimiter(redis_client=None)
    limiter.check("tenant:t1", limit=2, window_seconds=60)
    limiter.check("tenant:t1", limit=2, window_seconds=60)
    with pytest.raises(HTTPException) as exc:
        limiter.check("tenant:t1", limit=2, window_seconds=60)
    assert exc.value.status_code == 429
    assert exc.value.headers["Retry-After"] == "60"


class _FakeDb:
    def __init__(self):
        self.sessions: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}

    async def upsert_session(self, *, thread_id, tenant_id, user_id, namespace, session_name=None, message_count=0):
        existing = self.sessions.get(thread_id)
        if existing and existing["tenant_id"] != tenant_id:
            return
        self.sessions[thread_id] = {
            "thread_id": thread_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "namespace": namespace,
            "session_name": session_name or (existing["session_name"] if existing else "New Session"),
            "message_count": max(message_count, existing["message_count"] if existing else 0),
            "last_updated": "2026-12-23T12:00:00+00:00",
        }

    async def list_sessions(self, *, tenant_id, limit=100):
        return [
            {
                "thread_id": s["thread_id"],
                "session_name": s["session_name"],
                "message_count": s["message_count"],
                "last_updated": s["last_updated"],
            }
            for s in self.sessions.values()
            if s["tenant_id"] == tenant_id
        ]

    async def get_session(self, *, thread_id, tenant_id):
        s = self.sessions.get(thread_id)
        return s if s and s["tenant_id"] == tenant_id else None

    async def create_job(self, *, job_id, tenant_id, thread_id, namespace, filename, status="queued"):
        self.jobs[job_id] = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "thread_id": thread_id,
            "filename": filename,
            "status": status,
            "chunks_ingested": 0,
            "error": None,
            "created_at": "2026-12-23T12:00:00+00:00",
            "updated_at": "2026-12-23T12:00:00+00:00",
        }

    async def get_job(self, *, job_id, tenant_id):
        j = self.jobs.get(job_id)
        if not j or j["tenant_id"] != tenant_id:
            return None
        return {k: v for k, v in j.items() if k != "tenant_id"}


class _FakeAgent:
    def __init__(self):
        self.calls: list[tuple[dict, dict]] = []

    async def ainvoke(self, state, config):
        self.calls.append((state, config))
        return {"generation": "Mock answer", "route": "simple", "documents": []}

    async def aget_state(self, config):
        return SimpleNamespace(next=(), tasks=[], values={"chat_history": []})


class _FakeArqPool:
    def __init__(self):
        self.enqueued: list[tuple[str, dict]] = []

    async def enqueue_job(self, func_name, **kwargs):
        self.enqueued.append((func_name, kwargs))


def _build_test_app():
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.include_router(chat_router)
    app.state.db = _FakeDb()
    app.state.agent = _FakeAgent()
    app.state.arq_pool = _FakeArqPool()
    app.state.rate_limiter = RateLimiter(redis_client=None)
    return app


def test_api_auth_tenant_isolation_and_async_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(auth_mod.settings, "auth_enabled", True)
    monkeypatch.setattr(auth_mod.settings, "jwt_secret", "super-secret-test-key-32-bytes-long")
    monkeypatch.setattr(auth_mod.settings, "jwt_algorithm", "HS256")
    monkeypatch.setattr(auth_mod.settings, "auth_api_keys", "tenant_a:key-a,tenant_b:key-b")
    monkeypatch.setattr(auth_mod.settings, "upload_staging_dir", str(tmp_path))
    monkeypatch.setattr(auth_mod.settings, "max_upload_size_mb", 1)

    app = _build_test_app()
    client = TestClient(app)

    # Unauthenticated blocked
    assert client.get("/api/v1/sessions").status_code == 401

    # Valid JWT for tenant_a
    tok_a = jwt.encode(
        {"sub": "alice", "tenant_id": "tenant_a"},
        "super-secret-test-key-32-bytes-long",
        algorithm="HS256",
    )
    tid = str(uuid.uuid4())
    chat_res = client.post(
        "/api/v1/chat",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={"query": "Apple 2024 revenue?", "thread_id": tid},
    )
    assert chat_res.status_code == 200
    assert chat_res.headers["X-Request-ID"]
    # Server derived namespace must be used for BOTH session_id and checkpointer thread_id!
    state_arg, config_arg = app.state.agent.calls[0]
    assert state_arg["session_id"] == f"tenant:tenant_a:{tid}"
    assert config_arg["configurable"]["thread_id"] == f"tenant:tenant_a:{tid}"

    # Tenant B cannot read Tenant A's session
    cross = client.get(f"/api/v1/sessions/{tid}", headers={"X-API-Key": "key-b"})
    assert cross.status_code == 404
    assert client.get("/api/v1/sessions", headers={"X-API-Key": "key-b"}).json() == []

    # Valid PDF upload queues ARQ job (202 Accepted)
    up_res = client.post(
        "/api/v1/upload",
        headers={"X-API-Key": "key-a"},
        data={"thread_id": tid},
        files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.7 hello world"), "application/pdf")},
    )
    assert up_res.status_code == 202
    job_id = up_res.json()["job_id"]
    assert len(app.state.arq_pool.enqueued) == 1
    assert app.state.arq_pool.enqueued[0][1]["namespace"] == f"tenant:tenant_a:{tid}"

    # Tenant A sees job, Tenant B gets 404
    assert client.get(f"/api/v1/jobs/{job_id}", headers={"X-API-Key": "key-a"}).status_code == 200
    assert client.get(f"/api/v1/jobs/{job_id}", headers={"X-API-Key": "key-b"}).status_code == 404

    # Invalid PDF magic bytes rejected
    bad_pdf = client.post(
        "/api/v1/upload",
        headers={"X-API-Key": "key-a"},
        data={"thread_id": tid},
        files={"file": ("fake.pdf", io.BytesIO(b"not really pdf"), "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # Oversized upload rejected with 413
    too_big = client.post(
        "/api/v1/upload",
        headers={"X-API-Key": "key-a"},
        data={"thread_id": tid},
        files={"file": ("huge.pdf", io.BytesIO(b"%PDF-1.7" + b"X" * (1024 * 1024 + 10)), "application/pdf")},
    )
    assert too_big.status_code == 413

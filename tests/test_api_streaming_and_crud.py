"""Tests for Phase 5 SSE streaming, session rename/delete, jobs list, and rich history."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from finsight.api import auth as auth_mod
from finsight.api.main import RequestIDMiddleware
from finsight.api.rate_limit import RateLimiter
from finsight.api.routes import router as chat_router


class _RichFakeDb:
    def __init__(self):
        self.sessions: dict[str, dict] = {}
        self.messages: dict[str, list[dict]] = {}
        self.jobs: list[dict] = []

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

    async def rename_session(self, *, thread_id, tenant_id, session_name):
        s = await self.get_session(thread_id=thread_id, tenant_id=tenant_id)
        if not s:
            return False
        s["session_name"] = session_name
        return True

    async def delete_session(self, *, thread_id, tenant_id):
        s = await self.get_session(thread_id=thread_id, tenant_id=tenant_id)
        if not s:
            return False
        self.sessions.pop(thread_id, None)
        self.messages.pop(thread_id, None)
        return True

    async def append_message(self, *, thread_id, tenant_id, role, content, sources=None, citations=None, route=None, execution_time_ms=None, cached_at=None):
        self.messages.setdefault(thread_id, []).append({
            "role": role,
            "content": content,
            "sources": sources or [],
            "citations": citations or [],
            "route": route,
            "execution_time_ms": execution_time_ms,
            "cached_at": cached_at,
            "created_at": "2026-12-23T12:00:00+00:00",
        })

    async def get_session_messages(self, *, thread_id, tenant_id):
        return self.messages.get(thread_id, [])

    async def list_jobs(self, *, tenant_id, thread_id=None, limit=50):
        return [
            {k: v for k, v in j.items() if k != "tenant_id"}
            for j in self.jobs
            if j["tenant_id"] == tenant_id and (thread_id is None or j["thread_id"] == thread_id)
        ]


class _StreamingFakeAgent:
    async def astream_events(self, state, config, version="v2"):
        yield {"event": "on_chain_start", "name": "route_query"}
        yield {"event": "on_chain_start", "name": "generate"}
        yield {
            "event": "on_chat_model_stream",
            "metadata": {"langgraph_node": "generate"},
            "data": {"chunk": [{"type": "text", "text": "Apple earned "}]},
        }
        yield {
            "event": "on_chat_model_stream",
            "metadata": {"langgraph_node": "generate"},
            "data": {"chunk": [{"type": "text", "text": "$391B [C1]."}]},
        }

    async def aget_state(self, config):
        return SimpleNamespace(
            next=(),
            tasks=[],
            values={
                "generation": "Apple earned $391B [C1].",
                "route": "simple",
                "documents": [],
                "citations": [{"citation_id": "C1", "ticker": "AAPL", "source": "10-K"}],
                "chat_history": [],
            },
        )


def test_sse_stream_session_crud_and_jobs(monkeypatch):
    monkeypatch.setattr(auth_mod.settings, "auth_enabled", False)
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.include_router(chat_router)
    db = _RichFakeDb()
    app.state.db = db
    app.state.agent = _StreamingFakeAgent()
    app.state.arq_pool = None
    app.state.rate_limiter = RateLimiter(redis_client=None)

    client = TestClient(app)
    tid = str(uuid.uuid4())

    stream_res = client.post("/api/v1/chat/stream", json={"query": "Apple revenue?", "thread_id": tid})
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.headers["content-type"]
    body = stream_res.text
    assert "event: stage" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "Apple earned $391B [C1]." in body

    # Persisted rich history includes citations and route
    hist = client.get(f"/api/v1/sessions/{tid}").json()
    assert len(hist["messages"]) == 2
    assert hist["messages"][1]["citations"][0]["citation_id"] == "C1"
    assert hist["messages"][1]["route"] == "simple"

    # Jobs list endpoint returns tenant jobs
    db.jobs.append({
        "job_id": str(uuid.uuid4()),
        "tenant_id": "local",
        "thread_id": tid,
        "filename": "memo.pdf",
        "status": "completed",
        "chunks_ingested": 12,
        "error": None,
        "created_at": "2026-12-23T12:00:00+00:00",
        "updated_at": "2026-12-23T12:00:00+00:00",
    })
    jobs = client.get("/api/v1/jobs").json()
    assert len(jobs) == 1 and jobs[0]["filename"] == "memo.pdf"

    # Rename & delete session
    assert client.patch(f"/api/v1/sessions/{tid}", json={"session_name": "AAPL Deep Dive"}).status_code == 200
    assert client.get("/api/v1/sessions").json()[0]["session_name"] == "AAPL Deep Dive"
    assert client.delete(f"/api/v1/sessions/{tid}").status_code == 204
    assert client.get(f"/api/v1/sessions/{tid}").status_code == 404

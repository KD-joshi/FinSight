"""FastAPI v1 routes for chat, SSE streaming, HITL resume, uploads, jobs, and sessions."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from finsight.api.auth import (
    ALLOWED_UPLOAD_EXTENSIONS,
    AuthContext,
    derive_session_namespace,
    get_auth_context,
    sanitize_filename,
    validate_upload_magic_bytes,
    validate_uuid,
)
from finsight.api.dependencies import (
    get_app_agent,
    get_app_arq_pool,
    get_app_db,
    get_app_rate_limiter,
)
from finsight.api.rate_limit import RateLimiter, rate_limit_key
from finsight.api.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    ConsentRequest,
    JobStatusResponse,
    MessageInfo,
    SessionHistoryResponse,
    SessionInfo,
    SessionRenameRequest,
    SourceDocument,
    UploadJobResponse,
)
from finsight.config import settings
from finsight.db import Database
from finsight.utils.llm_provider import extract_text_content

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])

_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks

_STAGE_LABELS: dict[str, str] = {
    "condense_question": "Understanding follow-up context…",
    "route_query": "Routing financial query…",
    "market_data_node": "Fetching live market quote…",
    "plan_query": "Planning multi-step research…",
    "retrieve_subquery": "Searching filings & documents in parallel…",
    "merge_subqueries": "Merging multi-entity evidence…",
    "retrieve": "Retrieving relevant evidence…",
    "rerank_documents": "Reranking passages…",
    "rewrite_query": "Refining search query…",
    "generate": "Synthesizing cited answer…",
    "verify_answer": "Verifying citations & numbers…",
    "finalize_answer": "Finalizing response…",
    "surf_and_ingest_node": "Searching the web & ingesting sources…",
    "ask_human_consent": "Awaiting web-search approval…",
}

AuthDep = Annotated[AuthContext, Depends(get_auth_context)]
AgentDep = Annotated[Any, Depends(get_app_agent)]
DbDep = Annotated[Database, Depends(get_app_db)]
ArqDep = Annotated[Any, Depends(get_app_arq_pool)]
LimiterDep = Annotated[RateLimiter, Depends(get_app_rate_limiter)]


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", uuid.uuid4()))


def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, default=str)}\n\n"


def _format_chat_response(
    result: dict[str, Any],
    start_time: float,
    *,
    thread_id: str,
    requires_consent: bool = False,
    interrupt_payload: str | None = None,
) -> ChatResponse:
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    if requires_consent:
        return ChatResponse(
            answer=interrupt_payload
            or "I couldn't find enough local evidence. Should I search the web?",
            sources=[],
            citations=[],
            route="ask_human_consent",
            execution_time_ms=elapsed_ms,
            requires_consent=True,
            thread_id=thread_id,
        )

    generation = result.get("generation", "No answer generated.")
    route = result.get("route", "unknown")
    raw_docs = result.get("documents", [])
    sources = [SourceDocument(content=doc.page_content, metadata=doc.metadata) for doc in raw_docs]
    citations = [Citation(**c) for c in (result.get("citations") or [])]

    return ChatResponse(
        answer=generation,
        sources=sources,
        citations=citations,
        route=route,
        execution_time_ms=elapsed_ms,
        requires_consent=False,
        thread_id=thread_id,
        cached_at=result.get("cached_at"),
    )


def _extract_interrupt(state: Any) -> str | None:
    if not getattr(state, "next", None):
        return None
    interrupts = [t.interrupts for t in state.tasks if t.interrupts]
    if interrupts and interrupts[0]:
        return str(interrupts[0][0].value)
    return None


async def _persist_turn_if_supported(
    db: Database,
    *,
    thread_id: str,
    tenant_id: str,
    user_query: str | None,
    response: ChatResponse,
) -> None:
    if not hasattr(db, "append_message"):
        return
    if user_query is not None:
        await db.append_message(
            thread_id=thread_id,
            tenant_id=tenant_id,
            role="user",
            content=user_query,
        )
    await db.append_message(
        thread_id=thread_id,
        tenant_id=tenant_id,
        role="assistant",
        content=response.answer,
        sources=[s.model_dump() for s in response.sources],
        citations=[c.model_dump() for c in response.citations],
        route=response.route,
        execution_time_ms=response.execution_time_ms,
        cached_at=response.cached_at,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest,
    request: Request,
    auth: AuthDep,
    agent: AgentDep,
    db: DbDep,
    limiter: LimiterDep,
):
    """Process a financial question using the async LangGraph RAG pipeline."""
    limiter.check(rate_limit_key(request, auth.tenant_id))
    start_time = time.perf_counter()

    thread_id = validate_uuid(payload.thread_id) if payload.thread_id else str(uuid.uuid4())
    namespace = derive_session_namespace(auth.tenant_id, thread_id)
    config = {"configurable": {"thread_id": namespace}}

    try:
        session_name = payload.query.strip()
        if len(session_name) > 40:
            session_name = session_name[:37] + "..."
        await db.upsert_session(
            thread_id=thread_id,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            namespace=namespace,
            session_name=session_name,
        )

        result = await agent.ainvoke(
            {
                "question": payload.query,
                "session_id": namespace,
                "max_retries": payload.max_retries,
                "chat_history": [HumanMessage(content=payload.query)],
            },
            config=config,
        )

        state = await agent.aget_state(config)
        history = state.values.get("chat_history", []) if state and hasattr(state, "values") else []
        await db.upsert_session(
            thread_id=thread_id,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            namespace=namespace,
            session_name=session_name,
            message_count=max(len(history), 2),
        )

        interrupt_msg = _extract_interrupt(state)
        response = _format_chat_response(
            result,
            start_time,
            thread_id=thread_id,
            requires_consent=bool(getattr(state, "next", None)),
            interrupt_payload=interrupt_msg,
        )
        await _persist_turn_if_supported(
            db,
            thread_id=thread_id,
            tenant_id=auth.tenant_id,
            user_query=payload.query,
            response=response,
        )
        return response
    except HTTPException:
        raise
    except Exception as exc:
        req_id = _request_id(request)
        logger.exception("Error processing chat request [request_id=%s]", req_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"message": "Internal server error", "request_id": req_id},
        ) from exc


@router.post("/chat/stream")
async def chat_stream_endpoint(
    payload: ChatRequest,
    request: Request,
    auth: AuthDep,
    agent: AgentDep,
    db: DbDep,
    limiter: LimiterDep,
):
    """Stream live agent stage updates and tokens over Server-Sent Events (SSE)."""
    limiter.check(rate_limit_key(request, auth.tenant_id))
    start_time = time.perf_counter()

    thread_id = validate_uuid(payload.thread_id) if payload.thread_id else str(uuid.uuid4())
    namespace = derive_session_namespace(auth.tenant_id, thread_id)
    config = {"configurable": {"thread_id": namespace}}
    session_name = payload.query.strip()
    if len(session_name) > 40:
        session_name = session_name[:37] + "..."

    await db.upsert_session(
        thread_id=thread_id,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        namespace=namespace,
        session_name=session_name,
    )

    initial_state = {
        "question": payload.query,
        "session_id": namespace,
        "max_retries": payload.max_retries,
        "chat_history": [HumanMessage(content=payload.query)],
    }

    async def event_generator():
        last_node_sent: str | None = None
        try:
            yield _sse_event("meta", {"thread_id": thread_id})
            if hasattr(agent, "astream_events"):
                async for event in agent.astream_events(initial_state, config=config, version="v2"):
                    if await request.is_disconnected():
                        logger.info("Client disconnected during SSE stream [thread_id=%s].", thread_id)
                        return
                    ev_type = event.get("event")
                    ev_name = event.get("name", "")
                    if ev_type == "on_chain_start" and ev_name in _STAGE_LABELS and ev_name != last_node_sent:
                        last_node_sent = ev_name
                        yield _sse_event("stage", {"node": ev_name, "label": _STAGE_LABELS[ev_name]})
                    elif ev_type == "on_chat_model_stream":
                        meta = event.get("metadata") or {}
                        if meta.get("langgraph_node") == "generate":
                            chunk = event.get("data", {}).get("chunk")
                            token = extract_text_content(chunk)
                            if token:
                                yield _sse_event("token", {"text": token})
                state = await agent.aget_state(config)
                result = dict(state.values) if state and hasattr(state, "values") else {}
            else:
                result = await agent.ainvoke(initial_state, config=config)
                state = await agent.aget_state(config)

            if await request.is_disconnected():
                return

            history = state.values.get("chat_history", []) if state and hasattr(state, "values") else []
            await db.upsert_session(
                thread_id=thread_id,
                tenant_id=auth.tenant_id,
                user_id=auth.user_id,
                namespace=namespace,
                session_name=session_name,
                message_count=max(len(history), 2),
            )

            interrupt_msg = _extract_interrupt(state)
            response = _format_chat_response(
                result,
                start_time,
                thread_id=thread_id,
                requires_consent=bool(getattr(state, "next", None)),
                interrupt_payload=interrupt_msg,
            )
            await _persist_turn_if_supported(
                db,
                thread_id=thread_id,
                tenant_id=auth.tenant_id,
                user_query=payload.query,
                response=response,
            )
            yield _sse_event("done", response.model_dump())
        except Exception:
            req_id = _request_id(request)
            logger.exception("Error streaming chat request [request_id=%s]", req_id)
            yield _sse_event("error", {"message": "Internal server error", "request_id": req_id})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/resume", response_model=ChatResponse)
async def chat_resume_endpoint(
    payload: ConsentRequest,
    request: Request,
    auth: AuthDep,
    agent: AgentDep,
    db: DbDep,
    limiter: LimiterDep,
):
    """Resume a paused LangGraph session after human consent (with optional query edit)."""
    limiter.check(rate_limit_key(request, auth.tenant_id))
    start_time = time.perf_counter()
    thread_id = validate_uuid(payload.thread_id)

    owned = await db.get_session(thread_id=thread_id, tenant_id=auth.tenant_id)
    if owned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    config = {"configurable": {"thread_id": owned["namespace"]}}
    try:
        state = await agent.aget_state(config)
        if not getattr(state, "next", None):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No active paused session found for this thread.",
            )

        resume_value: Any = (
            {"proceed": payload.proceed, "edited_query": payload.edited_query}
            if payload.edited_query
            else payload.proceed
        )
        result = await agent.ainvoke(Command(resume=resume_value), config=config)
        new_state = await agent.aget_state(config)
        history = new_state.values.get("chat_history", []) if new_state and hasattr(new_state, "values") else []
        await db.upsert_session(
            thread_id=thread_id,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            namespace=owned["namespace"],
            message_count=len(history),
        )

        interrupt_msg = _extract_interrupt(new_state)
        response = _format_chat_response(
            result,
            start_time,
            thread_id=thread_id,
            requires_consent=bool(getattr(new_state, "next", None)),
            interrupt_payload=interrupt_msg,
        )
        await _persist_turn_if_supported(
            db,
            thread_id=thread_id,
            tenant_id=auth.tenant_id,
            user_query=None,
            response=response,
        )
        return response
    except HTTPException:
        raise
    except Exception as exc:
        req_id = _request_id(request)
        logger.exception("Error resuming chat request [request_id=%s]", req_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"message": "Internal server error", "request_id": req_id},
        ) from exc


@router.post("/upload", response_model=UploadJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    auth: AuthDep,
    db: DbDep,
    arq_pool: ArqDep,
    limiter: LimiterDep,
    file: Annotated[UploadFile, File(...)],
    thread_id: Annotated[str, Form(...)],
):
    """Validate and stage an uploaded file, then enqueue ARQ ingestion."""
    limiter.check(rate_limit_key(request, auth.tenant_id))
    safe_thread_id = validate_uuid(thread_id)
    namespace = derive_session_namespace(auth.tenant_id, safe_thread_id)
    safe_name = sanitize_filename(file.filename)
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF, XLSX, and CSV files are supported.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    job_id = str(uuid.uuid4())
    staging_path = settings.resolved_upload_staging_dir / f"{job_id}{ext}"

    total_written = 0
    header = b""
    try:
        with open(staging_path, "wb") as out_file:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                if not header:
                    header = chunk[:4096]
                    validate_upload_magic_bytes(ext, header)
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
                    )
                out_file.write(chunk)

        if total_written == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

        await db.upsert_session(
            thread_id=safe_thread_id,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            namespace=namespace,
        )
        await db.create_job(
            job_id=job_id,
            tenant_id=auth.tenant_id,
            thread_id=safe_thread_id,
            namespace=namespace,
            filename=safe_name,
            status="queued",
        )
        await arq_pool.enqueue_job(
            "ingest_uploaded_document",
            job_id=job_id,
            tenant_id=auth.tenant_id,
            thread_id=safe_thread_id,
            namespace=namespace,
            file_path=str(staging_path),
            filename=safe_name,
        )

        return UploadJobResponse(
            job_id=job_id,
            thread_id=safe_thread_id,
            filename=safe_name,
            status="queued",
        )
    except HTTPException:
        if staging_path.exists():
            staging_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if staging_path.exists():
            staging_path.unlink(missing_ok=True)
        req_id = _request_id(request)
        logger.exception("Error enqueueing upload [request_id=%s]", req_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"message": "Internal server error", "request_id": req_id},
        ) from exc
    finally:
        await file.close()


@router.get("/jobs", response_model=list[JobStatusResponse])
async def list_jobs(
    auth: AuthDep,
    db: DbDep,
    thread_id: Annotated[str | None, Query()] = None,
):
    """List tenant-scoped document ingestion jobs for the Document Library drawer."""
    safe_thread = validate_uuid(thread_id) if thread_id else None
    rows = await db.list_jobs(tenant_id=auth.tenant_id, thread_id=safe_thread)
    return [JobStatusResponse(**row) for row in rows]


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, auth: AuthDep, db: DbDep):
    """Fetch status of a tenant-scoped document ingestion job."""
    safe_job_id = validate_uuid(job_id, field_name="job_id")
    job = await db.get_job(job_id=safe_job_id, tenant_id=auth.tenant_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return JobStatusResponse(**job)


@router.get("/sessions", response_model=list[SessionInfo])
async def list_sessions(auth: AuthDep, db: DbDep):
    """List chat sessions belonging strictly to the authenticated tenant."""
    rows = await db.list_sessions(tenant_id=auth.tenant_id)
    return [SessionInfo(**row) for row in rows]


@router.patch("/sessions/{thread_id}", response_model=dict[str, str])
async def rename_session(
    thread_id: str,
    payload: SessionRenameRequest,
    auth: AuthDep,
    db: DbDep,
):
    """Rename a tenant-owned chat session."""
    safe_thread_id = validate_uuid(thread_id)
    updated = await db.rename_session(
        thread_id=safe_thread_id,
        tenant_id=auth.tenant_id,
        session_name=payload.session_name,
    )
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    return {"thread_id": safe_thread_id, "session_name": payload.session_name.strip()[:120]}


@router.delete("/sessions/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(thread_id: str, auth: AuthDep, db: DbDep):
    """Delete a tenant-owned chat session and its stored messages."""
    safe_thread_id = validate_uuid(thread_id)
    deleted = await db.delete_session(thread_id=safe_thread_id, tenant_id=auth.tenant_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")


@router.get("/sessions/{thread_id}", response_model=SessionHistoryResponse)
async def get_session_history(thread_id: str, auth: AuthDep, agent: AgentDep, db: DbDep):
    """Fetch persisted chat history (with citations/sources) for a tenant-owned session."""
    safe_thread_id = validate_uuid(thread_id)
    owned = await db.get_session(thread_id=safe_thread_id, tenant_id=auth.tenant_id)
    if owned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    if hasattr(db, "get_session_messages"):
        persisted = await db.get_session_messages(thread_id=safe_thread_id, tenant_id=auth.tenant_id)
        if persisted:
            return SessionHistoryResponse(
                thread_id=safe_thread_id,
                messages=[MessageInfo(**m) for m in persisted],
            )

    config = {"configurable": {"thread_id": owned["namespace"]}}
    try:
        state = await agent.aget_state(config)
        if not state or not hasattr(state, "values") or "chat_history" not in state.values:
            return SessionHistoryResponse(thread_id=safe_thread_id, messages=[])

        formatted = [
            MessageInfo(
                role="user" if msg.type == "human" else "assistant",
                content=str(msg.content),
            )
            for msg in state.values["chat_history"]
        ]
        return SessionHistoryResponse(thread_id=safe_thread_id, messages=formatted)
    except Exception as exc:
        logger.exception("Error fetching session history")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch session history.",
        ) from exc

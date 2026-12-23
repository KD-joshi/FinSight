"""Pydantic schemas for FinSight API requests and responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request payload for the chat and streaming chat endpoints."""

    query: str = Field(..., min_length=1, max_length=8000, description="The user's financial question")
    thread_id: str | None = Field(None, description="Optional UUID session ID for conversation memory")
    max_retries: int = Field(1, ge=0, le=5, description="Maximum retrieval retry attempts")


class SourceDocument(BaseModel):
    """Represents a source document chunk returned in the response."""

    content: str = Field(..., description="The text content of the document chunk")
    metadata: dict[str, Any] = Field(..., description="Metadata such as ticker, filing_type, and source")


class Citation(BaseModel):
    """Deterministic citation mapped from inline ``[C#]`` answer tags."""

    citation_id: str
    chunk_id: str | None = None
    doc_id: str | None = None
    title: str | None = None
    ticker: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    section: str | None = None
    page_number: int | None = None
    url: str | None = None
    source: str | None = None
    quote_span: str | None = None
    trust_tier: str | None = None


class ChatResponse(BaseModel):
    """Response payload for the chat endpoint."""

    answer: str = Field(..., description="The generated answer from the LangGraph agent")
    sources: list[SourceDocument] = Field(default_factory=list, description="Source chunks used for the answer")
    citations: list[Citation] = Field(default_factory=list, description="Structured [C#] citations for UI linking")
    route: str | None = Field(None, description="Reasoning route taken")
    execution_time_ms: float | None = Field(None, description="Execution time in milliseconds")
    requires_consent: bool = Field(default=False, description="True if paused for human consent")
    thread_id: str | None = Field(None, description="Canonical UUID session identifier")
    cached_at: str | None = Field(None, description="ISO timestamp if answer was served from cache")


class ConsentRequest(BaseModel):
    """Request payload for resuming a paused session."""

    thread_id: str = Field(..., description="The UUID session ID to resume")
    proceed: bool = Field(..., description="True to grant consent, False to cancel")
    edited_query: str | None = Field(None, max_length=350, description="Optional user-edited search query")


class SessionRenameRequest(BaseModel):
    """Request payload for renaming a chat session."""

    session_name: str = Field(..., min_length=1, max_length=120)


class UploadJobResponse(BaseModel):
    """Response payload returned when an upload is queued for async ingestion."""

    job_id: str
    thread_id: str
    filename: str
    status: str = "queued"


class JobStatusResponse(BaseModel):
    """Status payload for a background document ingestion job."""

    job_id: str
    thread_id: str
    filename: str | None = None
    status: str
    chunks_ingested: int = 0
    error: str | None = None
    created_at: str
    updated_at: str


class SessionInfo(BaseModel):
    thread_id: str
    last_updated: str
    message_count: int
    session_name: str | None = None


class MessageInfo(BaseModel):
    role: str
    content: str
    sources: list[SourceDocument] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    route: str | None = None
    execution_time_ms: float | None = None
    cached_at: str | None = None
    created_at: str | None = None


class SessionHistoryResponse(BaseModel):
    thread_id: str
    messages: list[MessageInfo]

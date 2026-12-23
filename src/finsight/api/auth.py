"""Authentication, server-derived tenant scoping, and upload validation helpers."""

from __future__ import annotations

import hmac
import os
import re
import uuid
from typing import Any

import jwt
from fastapi import HTTPException, Request, status
from pydantic import BaseModel

from finsight.config import settings

_TENANT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".xlsx", ".csv"}


class AuthContext(BaseModel):
    """Verified caller identity attached to every API request."""

    tenant_id: str
    user_id: str
    authenticated: bool = False


def _sanitize_tenant_id(raw: str) -> str:
    cleaned = raw.strip()
    if not _TENANT_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid tenant identifier.",
        )
    return cleaned


def validate_uuid(raw_id: str, *, field_name: str = "thread_id") -> str:
    """Ensure client-supplied IDs are strict canonical UUIDs."""
    try:
        return str(uuid.UUID(raw_id.strip()))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {field_name}: must be a UUID.",
        ) from exc


def derive_session_namespace(tenant_id: str, thread_id: str) -> str:
    """Derive a Pinecone namespace strictly server-side from verified tenant + UUID thread."""
    safe_tenant = _sanitize_tenant_id(tenant_id)
    safe_thread = validate_uuid(thread_id, field_name="thread_id")
    return f"tenant:{safe_tenant}:{safe_thread}"


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal and unsafe characters from uploaded filenames."""
    base = os.path.basename((filename or "upload").strip())
    base = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return base[:128] or "upload"


def validate_upload_magic_bytes(ext: str, header: bytes) -> None:
    """Verify file contents match the declared extension's expected signature."""
    ext_lower = ext.lower()
    if ext_lower not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF, XLSX, and CSV files are supported.",
        )
    if not header:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if ext_lower == ".pdf" and not header.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file signature.",
        )
    if ext_lower == ".xlsx" and not header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid XLSX file signature.",
        )
    if ext_lower == ".csv":
        if b"\x00" in header:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid CSV file: binary null bytes detected.",
            )
        try:
            header.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid CSV file: must be UTF-8 encoded text.",
            ) from exc


def _parse_api_keys(raw_keys: str) -> list[tuple[str, str]]:
    """Parse ``tenant:key`` or plain ``key`` entries from ``AUTH_API_KEYS``."""
    entries: list[tuple[str, str]] = []
    for item in raw_keys.split(","):
        token = item.strip()
        if not token:
            continue
        if ":" in token:
            tenant, secret = token.split(":", 1)
            if tenant.strip() and secret.strip():
                entries.append((tenant.strip(), secret.strip()))
        else:
            entries.append((settings.default_tenant_id, token))
    return entries


def _verify_bearer_jwt(token: str) -> AuthContext:
    if not settings.jwt_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server JWT secret is not configured.",
        )
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
        ) from exc

    user_id = str(payload.get("sub") or "").strip()
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token missing subject claim.",
        )
    tenant_raw = str(payload.get("tenant_id") or user_id)
    tenant_id = _sanitize_tenant_id(tenant_raw)
    return AuthContext(tenant_id=tenant_id, user_id=user_id, authenticated=True)


async def get_auth_context(request: Request) -> AuthContext:
    """Resolve verified ``AuthContext`` from JWT Bearer or ``X-API-Key``.

    When ``AUTH_ENABLED=false`` (local dev default), returns a local
    single-user context while still enforcing server-derived namespace scoping.
    """
    if not settings.auth_enabled:
        return AuthContext(
            tenant_id=_sanitize_tenant_id(settings.default_tenant_id),
            user_id="local-user",
            authenticated=False,
        )

    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        return _verify_bearer_jwt(token)

    api_key = request.headers.get("x-api-key", "").strip()
    if api_key:
        for tenant_id, expected in _parse_api_keys(settings.auth_api_keys):
            if hmac.compare_digest(api_key, expected):
                return AuthContext(
                    tenant_id=_sanitize_tenant_id(tenant_id),
                    user_id=f"apikey:{tenant_id}",
                    authenticated=True,
                )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
    )

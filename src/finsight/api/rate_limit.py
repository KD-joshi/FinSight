"""Redis-backed fixed-window API rate limiter."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import HTTPException, Request, status

from finsight.config import settings

logger = logging.getLogger(__name__)


class RateLimiter:
    """Rate limiter backed by Redis (with graceful in-memory fallback option)."""

    def __init__(self, redis_client: Any | None = None) -> None:
        self._redis = redis_client
        self._memory: dict[str, tuple[int, float]] = {}

    def check(self, key: str, *, limit: int | None = None, window_seconds: int | None = None) -> None:
        """Raise HTTP 429 if ``key`` exceeds ``limit`` requests in ``window_seconds``."""
        max_reqs = limit if limit is not None else settings.rate_limit_requests
        window = window_seconds if window_seconds is not None else settings.rate_limit_window_seconds
        if max_reqs <= 0 or window <= 0:
            return

        if self._redis is not None:
            try:
                bucket = int(time.time() // window)
                redis_key = f"finsight:rl:{key}:{bucket}"
                count = int(self._redis.incr(redis_key))
                if count == 1:
                    self._redis.expire(redis_key, window + 1)
                if count > max_reqs:
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail="Rate limit exceeded. Please retry shortly.",
                        headers={"Retry-After": str(window)},
                    )
                return
            except HTTPException:
                raise
            except Exception:
                logger.warning("Redis rate limiter unavailable; falling back to in-memory counter.")

        now = time.time()
        window_start = int(now // window)
        count, stored_window = self._memory.get(key, (0, window_start))
        if stored_window != window_start:
            count = 0
            stored_window = window_start
        count += 1
        self._memory[key] = (count, stored_window)
        if count > max_reqs:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry shortly.",
                headers={"Retry-After": str(window)},
            )


def rate_limit_key(request: Request, tenant_id: str | None = None) -> str:
    """Identify the caller by verified tenant ID or client IP address."""
    if tenant_id:
        return f"tenant:{tenant_id}"
    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"

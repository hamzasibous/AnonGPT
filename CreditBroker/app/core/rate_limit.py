from __future__ import annotations

import threading
import time
from collections import deque

from fastapi import HTTPException, Request, status

from app.core.config import get_settings

# Simple in-memory fixed-window limiter (single-process). Good enough for the
# service skeleton; replace with Redis/shared store in multi-instance deployments.
_lock = threading.Lock()
_buckets: dict[str, deque[float]] = {}


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        ip = forwarded.split(",")[0].strip()
    elif request.client and request.client.host:
        ip = request.client.host
    else:
        ip = "unknown"
    # Scope by path group to avoid one noisy endpoint starving others.
    path = request.url.path
    return f"{ip}:{path.split('/')[1] if len(path.split('/')) > 1 else 'root'}"


async def rate_limit(request: Request) -> None:
    settings = get_settings()
    limit = settings.rate_limit_requests
    window = settings.rate_limit_window_seconds
    now = time.monotonic()
    key = _client_key(request)

    with _lock:
        bucket = _buckets.get(key)
        if bucket is None:
            bucket = deque()
            _buckets[key] = bucket
        cutoff = now - window
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
            )
        bucket.append(now)

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from app.core.config import Settings, get_settings


def _constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_request_signature(
    *,
    secret: str,
    timestamp: str,
    method: str,
    path: str,
    body: bytes,
) -> str:
    """Compute the HMAC-SHA256 signature for a platform request.

    Canonical string:
        "{timestamp}.{METHOD}.{path}.{sha256(body)}"

    - `path` must be the request path (e.g. "/v1/platform/users/resolve").
    - `body` is the raw request body bytes (empty for typical GETs).
    """
    body_hash = _sha256_hex(body)
    canonical = f"{timestamp}.{method.upper()}.{path}.{body_hash}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class PlatformPrincipal:
    """Authenticated platform service identity (service-to-service)."""

    platform: str
    auth_mode: str  # "api_key" or "api_key+hmac"
    external_user_id: str | None = None


async def require_platform_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    x_platform_key: str | None = Header(default=None, alias="X-Platform-Key"),
    x_platform_timestamp: str | None = Header(default=None, alias="X-Platform-Timestamp"),
    x_platform_signature: str | None = Header(default=None, alias="X-Platform-Signature"),
    x_platform_user_id: str | None = Header(default=None, alias="X-Platform-User-Id"),
) -> PlatformPrincipal:
    """Authenticate a request from the anon gpt platform.

    Required:
      - X-Platform-Key: must match configured PLATFORM_SERVICE_API_KEY.

    Optional hardening (enabled when PLATFORM_HMAC_SECRET is set):
      - X-Platform-Timestamp: unix epoch seconds
      - X-Platform-Signature: HMAC-SHA256 over the canonical request string

    This is server-to-server authentication. It does NOT trust end-user cookies
    or browser sessions.
    """
    if not x_platform_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing platform service credentials.",
        )

    if not _constant_time_equals(x_platform_key, settings.platform_service_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid platform service credentials.",
        )

    auth_mode = "api_key"

    if settings.hmac_signing_enabled:
        if not x_platform_timestamp or not x_platform_signature:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing platform request signature.",
            )

        try:
            ts_int = int(x_platform_timestamp)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid platform request timestamp.",
            ) from None

        now = int(time.time())
        max_age = settings.platform_signature_max_age_seconds
        if abs(now - ts_int) > max_age:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Platform request timestamp is outside the allowed window.",
            )

        body = await request.body()
        expected = compute_request_signature(
            secret=settings.platform_hmac_secret,
            timestamp=x_platform_timestamp,
            method=request.method,
            path=request.url.path,
            body=body,
        )
        if not _constant_time_equals(x_platform_signature.lower(), expected.lower()):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid platform request signature.",
            )
        auth_mode = "api_key+hmac"

    external_user_id = x_platform_user_id.strip() if x_platform_user_id else None
    if external_user_id == "":
        external_user_id = None

    return PlatformPrincipal(
        platform=settings.platform_name,
        auth_mode=auth_mode,
        external_user_id=external_user_id,
    )

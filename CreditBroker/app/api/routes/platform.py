from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import PlatformPrincipal, require_platform_service
from app.db.session import get_db
from app.schemas.platform import (
    PlatformAuthInfoResponse,
    PlatformUserResolveRequest,
    PlatformUserResponse,
)
from app.services.platform_users import get_user_by_external_id, resolve_or_create_user

router = APIRouter(prefix="/v1/platform", tags=["platform"])


@router.get("/auth/verify", response_model=PlatformAuthInfoResponse)
def verify_platform_auth(
    principal: PlatformPrincipal = Depends(require_platform_service),
) -> PlatformAuthInfoResponse:
    """Verify platform service credentials (and signature, when enabled).

    Used by the anon gpt platform to confirm the integration is configured.
    """
    return PlatformAuthInfoResponse(
        authenticated=True,
        platform=principal.platform,
        auth_mode=principal.auth_mode,
        external_user_id=principal.external_user_id,
    )


@router.post(
    "/users/resolve",
    response_model=PlatformUserResponse,
    status_code=status.HTTP_200_OK,
    summary="Resolve or create a platform user mapping",
)
def resolve_platform_user(
    payload: PlatformUserResolveRequest,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
    settings: Settings = Depends(get_settings),
) -> PlatformUserResponse:
    """Idempotently map an anon-gpt platform user to a local broker user.

    Security model:
    - Only the trusted platform service can call this (API key + optional HMAC).
    - The platform is the source of truth for identity; we only store a mapping.
    - If the caller provides X-Platform-User-Id, it must match the payload
      (prevents a confused/mismatched caller from resolving a different user).
    """
    if (
        principal.external_user_id
        and principal.external_user_id != payload.external_user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="X-Platform-User-Id does not match payload.external_user_id.",
        )

    user, _created = resolve_or_create_user(
        db, platform=principal.platform, payload=payload
    )
    # Echo the configured platform name for consistency.
    return PlatformUserResponse.model_validate(user)


@router.get(
    "/users/{external_user_id}",
    response_model=PlatformUserResponse,
    summary="Get a mapped platform user",
)
def get_platform_user(
    external_user_id: str,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
) -> PlatformUserResponse:
    """Look up a local user mapping by the platform's external user ID."""
    if principal.external_user_id and principal.external_user_id != external_user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="X-Platform-User-Id does not match requested user.",
        )

    user = get_user_by_external_id(
        db, platform=principal.platform, external_user_id=external_user_id
    )
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    return PlatformUserResponse.model_validate(user)

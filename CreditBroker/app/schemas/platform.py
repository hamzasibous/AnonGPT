from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PlatformUserResolveRequest(BaseModel):
    """Request from the anon gpt platform to resolve/create a local user mapping.

    The platform is the source of truth for user identity. This server stores a
    stable internal UUID mapped to the platform's external user ID.
    """

    external_user_id: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="User identifier as known by the anon gpt platform (source of truth).",
        examples=["usr_12345"],
    )
    email: str | None = Field(
        default=None,
        max_length=320,
        description="Optional email from the platform (for operator support/audit).",
    )
    display_name: str | None = Field(
        default=None,
        max_length=255,
        description="Optional display name from the platform.",
    )
    metadata: dict[str, str] | None = Field(
        default=None,
        description="Optional small string metadata map from the platform.",
    )


class PlatformUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str = Field(description="Internal Credit Broker user ID (UUID).")
    platform: str = Field(description="Platform name (e.g. anon-gpt).")
    external_user_id: str = Field(description="User ID on the upstream platform.")
    email: str | None = None
    display_name: str | None = None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class PlatformAuthInfoResponse(BaseModel):
    """Response for verifying platform service authentication."""

    authenticated: bool
    platform: str
    auth_mode: str = Field(description="api_key or api_key+hmac")
    external_user_id: str | None = Field(
        default=None,
        description="External user ID echoed when provided via X-Platform-User-Id.",
    )


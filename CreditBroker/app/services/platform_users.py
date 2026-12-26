from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.user import User
from app.schemas.platform import PlatformUserResolveRequest


def get_user_by_external_id(
    db: Session, *, platform: str, external_user_id: str
) -> User | None:
    stmt = select(User).where(
        User.platform == platform,
        User.external_user_id == external_user_id,
    )
    return db.scalar(stmt)


def resolve_or_create_user(
    db: Session,
    *,
    platform: str,
    payload: PlatformUserResolveRequest,
) -> tuple[User, bool]:
    """Resolve a platform user to a local broker user, creating if needed.

    Idempotent: the (platform, external_user_id) pair uniquely identifies a
    local user. Existing records are updated with any newly provided profile
    fields (the platform remains the source of truth).
    """
    user = get_user_by_external_id(
        db, platform=platform, external_user_id=payload.external_user_id
    )
    created = False
    if user is None:
        user = User(
            platform=platform,
            external_user_id=payload.external_user_id,
            email=payload.email,
            display_name=payload.display_name,
            metadata_json=payload.metadata,
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user, True

    # Update profile fields if the platform sent them.
    changed = False
    if payload.email is not None and payload.email != user.email:
        user.email = payload.email
        changed = True
    if payload.display_name is not None and payload.display_name != user.display_name:
        user.display_name = payload.display_name
        changed = True
    if payload.metadata is not None and payload.metadata != user.metadata_json:
        user.metadata_json = payload.metadata
        changed = True
    if changed:
        db.add(user)
        db.commit()
        db.refresh(user)

    return user, created

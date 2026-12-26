from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.payment_request import (
    PaymentRequest,
    PaymentRequestStatus,
    generate_payment_reference,
)
from app.models.user import User
from app.schemas.payment_request import PaymentRequestCreate
from app.services.platform_users import get_user_by_external_id


class PaymentRequestError(ValueError):
    """Base service error for payment request operations."""


class PaymentRequestNotFound(PaymentRequestError):
    pass


class PaymentRequestConflict(PaymentRequestError):
    pass


class InvalidPaymentRequestTransition(PaymentRequestError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    """Normalize datetimes for safe comparison.

    SQLite often returns naive datetimes; Postgres returns tz-aware. We treat
    naive values as UTC to keep comparisons stable.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_currency(value: str) -> str:
    return value.strip().upper()


def _normalize_crypto(value: str | None) -> str | None:
    if value is None:
        return None
    v = value.strip().upper()
    return v or None


# Allowed status transitions. This keeps the lifecycle explicit and auditable.
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    PaymentRequestStatus.PENDING.value: {
        PaymentRequestStatus.PROCESSING.value,
        PaymentRequestStatus.PAID.value,
        PaymentRequestStatus.EXPIRED.value,
        PaymentRequestStatus.CANCELLED.value,
        PaymentRequestStatus.FAILED.value,
    },
    PaymentRequestStatus.PROCESSING.value: {
        PaymentRequestStatus.PAID.value,
        PaymentRequestStatus.EXPIRED.value,
        PaymentRequestStatus.CANCELLED.value,
        PaymentRequestStatus.FAILED.value,
    },
    PaymentRequestStatus.PAID.value: set(),
    PaymentRequestStatus.EXPIRED.value: set(),
    PaymentRequestStatus.CANCELLED.value: set(),
    PaymentRequestStatus.FAILED.value: set(),
}


def effective_status(pr: PaymentRequest, *, now: datetime | None = None) -> str:
    """Return the effective status, treating overdue pending requests as expired.

    We do not persist this automatically on read to avoid surprise writes; callers
    that need persistence should use `mark_expired_if_needed`.
    """
    now = _as_utc(now) or _utcnow()
    expires_at = _as_utc(pr.expires_at)
    if (
        pr.status == PaymentRequestStatus.PENDING.value
        and expires_at is not None
        and expires_at <= now
    ):
        return PaymentRequestStatus.EXPIRED.value
    return pr.status


def mark_expired_if_needed(db: Session, pr: PaymentRequest, *, now: datetime | None = None) -> PaymentRequest:
    """Persist expiration for an overdue pending request."""
    now = _as_utc(now) or _utcnow()
    expires_at = _as_utc(pr.expires_at)
    if pr.status == PaymentRequestStatus.PENDING.value and expires_at is not None and expires_at <= now:
        pr.status = PaymentRequestStatus.EXPIRED.value
        db.add(pr)
        db.commit()
        db.refresh(pr)
    return pr


def create_payment_request(
    db: Session,
    *,
    platform: str,
    payload: PaymentRequestCreate,
    settings: Settings,
) -> PaymentRequest:
    """Create a payment request for an existing mapped platform user.

    The platform must have resolved the user first (Phase 2). We keep that
    explicit so user mapping stays the single identity entry point.
    """
    user = get_user_by_external_id(db, platform=platform, external_user_id=payload.external_user_id)
    if user is None:
        raise PaymentRequestNotFound(
            "Platform user is not mapped. Resolve the user first via /v1/platform/users/resolve."
        )
    if not user.is_active:
        raise PaymentRequestConflict("User is not active.")

    now = _utcnow()
    expires_in = payload.expires_in_minutes or settings.payment_request_expiry_minutes
    expires_at = now + timedelta(minutes=expires_in)

    currency = _normalize_currency(payload.currency or settings.payment_default_currency)
    amount = Decimal(payload.amount)

    # Single-wallet mode: user sends crypto to the configured deposit wallet.
    # The payment reference is used to match the incoming transaction.
    wallet_address = (settings.payment_deposit_wallet_address or "").strip() or None
    configured_network = (settings.payment_deposit_wallet_network or "").strip().upper() or None
    crypto_network = _normalize_crypto(payload.crypto_network) or configured_network

    # Generate a unique reference; retry on the extremely unlikely collision.
    last_error: IntegrityError | None = None
    for _ in range(5):
        pr = PaymentRequest(
            user_id=user.id,
            payment_reference=generate_payment_reference(),
            amount=amount,
            currency=currency,
            crypto_currency=_normalize_crypto(payload.crypto_currency),
            crypto_network=crypto_network,
            wallet_address=wallet_address,
            status=PaymentRequestStatus.PENDING.value,
            platform_order_id=(payload.platform_order_id.strip() if payload.platform_order_id else None),
            description=payload.description,
            metadata_json=payload.metadata,
            expires_at=expires_at,
        )
        db.add(pr)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            last_error = exc
            # Likely a payment_reference collision; retry.
            continue
        db.refresh(pr)
        return pr

    raise PaymentRequestConflict("Could not generate a unique payment reference.") from last_error


def get_payment_request(
    db: Session, *, payment_request_id: str, platform: str
) -> PaymentRequest | None:
    stmt = (
        select(PaymentRequest)
        .join(User, PaymentRequest.user_id == User.id)
        .where(PaymentRequest.id == payment_request_id, User.platform == platform)
    )
    return db.scalar(stmt)


def get_payment_request_by_reference(
    db: Session, *, payment_reference: str, platform: str
) -> PaymentRequest | None:
    stmt = (
        select(PaymentRequest)
        .join(User, PaymentRequest.user_id == User.id)
        .where(PaymentRequest.payment_reference == payment_reference, User.platform == platform)
    )
    return db.scalar(stmt)


def list_payment_requests_for_user(
    db: Session,
    *,
    platform: str,
    external_user_id: str,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[PaymentRequest], int]:
    base = (
        select(PaymentRequest)
        .join(User, PaymentRequest.user_id == User.id)
        .where(User.platform == platform, User.external_user_id == external_user_id)
    )
    if status:
        base = base.where(PaymentRequest.status == status)

    total_stmt = select(func.count()).select_from(base.subquery())
    total = db.scalar(total_stmt) or 0

    stmt = base.order_by(PaymentRequest.created_at.desc()).limit(limit).offset(offset)
    items = list(db.scalars(stmt).all())
    return items, int(total)


def transition_payment_request_status(
    db: Session,
    *,
    pr: PaymentRequest,
    new_status: str,
    reason: str | None = None,
) -> PaymentRequest:
    """Apply a validated status transition.

    `reason` is accepted for audit/logging surface; persistence of a full audit
    log can be added in a later phase (the field is recorded via API contract now).
    """
    now = _utcnow()
    current = effective_status(pr, now=now)

    # If it's overdue pending, persist expiration before considering other transitions.
    if current == PaymentRequestStatus.EXPIRED.value and pr.status == PaymentRequestStatus.PENDING.value:
        pr = mark_expired_if_needed(db, pr, now=now)
        current = pr.status

    if new_status == current:
        return pr

    allowed = ALLOWED_TRANSITIONS.get(current, set())
    if new_status not in allowed:
        raise InvalidPaymentRequestTransition(
            f"Cannot transition payment request from '{current}' to '{new_status}'."
        )

    pr.status = new_status
    if new_status == PaymentRequestStatus.PAID.value:
        pr.paid_at = now
    if new_status == PaymentRequestStatus.CANCELLED.value:
        pr.cancelled_at = now
    if new_status == PaymentRequestStatus.EXPIRED.value:
        # expires_at remains the source; status reflects the transition.
        pass
    # reason is intentionally unused beyond validation/contract for now (audit log later).
    _ = reason

    db.add(pr)
    db.commit()
    db.refresh(pr)
    return pr

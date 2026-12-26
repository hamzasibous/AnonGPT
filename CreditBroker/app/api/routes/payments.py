from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit
from app.core.security import PlatformPrincipal, require_platform_service
from app.db.session import get_db
from app.schemas.payment_request import (
    PaymentRequestCreate,
    PaymentRequestListResponse,
    PaymentRequestResponse,
    PaymentRequestStatusUpdate,
)
from app.schemas.payment_transaction import (
    CreditDeliveryResponse,
    ManualConfirmRequest,
    PaymentProcessingResponse,
    PaymentTransactionResponse,
)
from app.services.payment_requests import (
    InvalidPaymentRequestTransition,
    PaymentRequestConflict,
    PaymentRequestNotFound,
    create_payment_request,
    effective_status,
    get_payment_request,
    get_payment_request_by_reference,
    list_payment_requests_for_user,
    mark_expired_if_needed,
    transition_payment_request_status,
)
from app.services.payments import (
    PaymentConflict as ProcessingConflict,
    PaymentNotFound as ProcessingNotFound,
    deliver_credits_to_platform,
    get_delivery_for_request,
    process_manual_confirmation,
)

router = APIRouter(prefix="/v1/platform/payment-requests", tags=["payments"], dependencies=[Depends(rate_limit)])


def _to_response(pr) -> PaymentRequestResponse:
    # Compute effective status for display without forcing a write on plain reads.
    # (Expired pending requests are also persisted when explicitly transitioned/listed.)
    eff = effective_status(pr)
    return PaymentRequestResponse(
        id=pr.id,
        payment_reference=pr.payment_reference,
        user_id=pr.user_id,
        external_user_id=pr.user.external_user_id,
        platform=pr.user.platform,
        amount=pr.amount,
        currency=pr.currency,
        crypto_currency=pr.crypto_currency,
        crypto_network=pr.crypto_network,
        wallet_address=pr.wallet_address,
        status=eff,  # type: ignore[arg-type]
        platform_order_id=pr.platform_order_id,
        description=pr.description,
        expires_at=pr.expires_at,
        paid_at=pr.paid_at,
        cancelled_at=pr.cancelled_at,
        created_at=pr.created_at,
        updated_at=pr.updated_at,
        is_expired=(eff == "expired"),
        credits_amount=pr.credits_amount,
    )


def _enforce_user_scope(principal: PlatformPrincipal, external_user_id: str) -> None:
    if principal.external_user_id and principal.external_user_id != external_user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="X-Platform-User-Id does not match the requested user.",
        )


@router.post(
    "",
    response_model=PaymentRequestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a payment request",
)
def create_payment_request_endpoint(
    payload: PaymentRequestCreate,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
    settings: Settings = Depends(get_settings),
) -> PaymentRequestResponse:
    """Create a crypto payment request for a mapped platform user.

    The anon gpt platform should call this after resolving the user. The returned
    `payment_reference` is the unique reference to show/share for the payment.
    """
    _enforce_user_scope(principal, payload.external_user_id)
    try:
        pr = create_payment_request(
            db, platform=principal.platform, payload=payload, settings=settings
        )
    except PaymentRequestNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PaymentRequestConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _to_response(pr)


@router.get(
    "",
    response_model=PaymentRequestListResponse,
    summary="List payment requests for a platform user",
)
def list_payment_requests_endpoint(
    external_user_id: str = Query(..., min_length=1, max_length=255),
    status_filter: str | None = Query(
        default=None,
        alias="status",
        description="Optional exact status filter.",
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
) -> PaymentRequestListResponse:
    """List payment requests for a platform user (newest first)."""
    _enforce_user_scope(principal, external_user_id)
    items, total = list_payment_requests_for_user(
        db,
        platform=principal.platform,
        external_user_id=external_user_id,
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    # Persist expiration for overdue pending items we touch.
    persisted: list = []
    for pr in items:
        persisted.append(mark_expired_if_needed(db, pr))
    return PaymentRequestListResponse(
        items=[_to_response(pr) for pr in persisted],
        total=total,
    )


@router.get(
    "/by-reference/{payment_reference}",
    response_model=PaymentRequestResponse,
    summary="Get a payment request by reference",
)
def get_payment_request_by_reference_endpoint(
    payment_reference: str,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
) -> PaymentRequestResponse:
    pr = get_payment_request_by_reference(
        db, payment_reference=payment_reference, platform=principal.platform
    )
    if pr is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Payment request not found.")
    _enforce_user_scope(principal, pr.user.external_user_id)
    pr = mark_expired_if_needed(db, pr)
    return _to_response(pr)


@router.get(
    "/{payment_request_id}",
    response_model=PaymentRequestResponse,
    summary="Get a payment request by ID",
)
def get_payment_request_endpoint(
    payment_request_id: str,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
) -> PaymentRequestResponse:
    pr = get_payment_request(db, payment_request_id=payment_request_id, platform=principal.platform)
    if pr is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Payment request not found.")
    _enforce_user_scope(principal, pr.user.external_user_id)
    pr = mark_expired_if_needed(db, pr)
    return _to_response(pr)


@router.post(
    "/{payment_request_id}/status",
    response_model=PaymentRequestResponse,
    summary="Transition a payment request status",
)
def update_payment_request_status_endpoint(
    payment_request_id: str,
    payload: PaymentRequestStatusUpdate,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
) -> PaymentRequestResponse:
    """Update payment status with server-side transition validation.

    Typical uses: cancel a pending request, or mark expired/processing.
    For confirmed crypto payments use the confirm/webhook endpoints so credits
    are calculated and delivered exactly once.
    """
    pr = get_payment_request(db, payment_request_id=payment_request_id, platform=principal.platform)
    if pr is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Payment request not found.")
    _enforce_user_scope(principal, pr.user.external_user_id)

    try:
        pr = transition_payment_request_status(db, pr=pr, new_status=payload.status, reason=payload.reason)
    except InvalidPaymentRequestTransition as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _to_response(pr)


def _pr_dict(pr) -> dict:
    return {
        'id': pr.id,
        'payment_reference': pr.payment_reference,
        'user_id': pr.user_id,
        'external_user_id': pr.user.external_user_id,
        'platform': pr.user.platform,
        'amount': str(pr.amount),
        'currency': pr.currency,
        'crypto_currency': pr.crypto_currency,
        'crypto_network': pr.crypto_network,
        'wallet_address': pr.wallet_address,
        'status': effective_status(pr),
        'credits_amount': str(pr.credits_amount) if pr.credits_amount is not None else None,
        'expires_at': pr.expires_at.isoformat() if pr.expires_at else None,
        'paid_at': pr.paid_at.isoformat() if pr.paid_at else None,
    }


@router.post(
    "/{payment_request_id}/confirm",
    response_model=PaymentProcessingResponse,
    summary="Confirm a payment and deliver credits (idempotent)",
)
def confirm_payment_request_endpoint(
    payment_request_id: str,
    payload: ManualConfirmRequest,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
    settings: Settings = Depends(get_settings),
) -> PaymentProcessingResponse:
    """Manually confirm a matched crypto deposit for a payment request.

    This is the trusted operator/platform action for the single-wallet flow:
    once a deposit to the configured wallet is matched to this request's
    reference, confirm it here. Credits are calculated and delivery is attempted.
    Safe to retry (idempotent by provider_tx_id / payment request).
    """
    pr = get_payment_request(db, payment_request_id=payment_request_id, platform=principal.platform)
    if pr is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Payment request not found.")
    _enforce_user_scope(principal, pr.user.external_user_id)

    try:
        pr, tx, delivery, duplicate, credited = process_manual_confirmation(
            db,
            pr=pr,
            provider=payload.provider,
            provider_tx_id=payload.provider_tx_id,
            tx_hash=payload.tx_hash,
            amount=payload.amount,
            currency=payload.currency,
            confirmations=payload.confirmations,
            metadata=payload.metadata,
            settings=settings,
        )
    except ProcessingNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ProcessingConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return PaymentProcessingResponse(
        payment_request=_pr_dict(pr),
        transaction=PaymentTransactionResponse.model_validate(tx),
        delivery=CreditDeliveryResponse.model_validate(delivery) if delivery else None,
        duplicate=duplicate,
        credited=credited,
    )


@router.post(
    "/{payment_request_id}/retry-delivery",
    response_model=CreditDeliveryResponse,
    summary="Retry credit delivery to the platform",
)
def retry_delivery_endpoint(
    payment_request_id: str,
    db: Session = Depends(get_db),
    principal: PlatformPrincipal = Depends(require_platform_service),
    settings: Settings = Depends(get_settings),
) -> CreditDeliveryResponse:
    """Retry notifying the anon gpt platform for a paid request.

    Safe to call repeatedly: delivery is marked delivered only once.
    """
    pr = get_payment_request(db, payment_request_id=payment_request_id, platform=principal.platform)
    if pr is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Payment request not found.")
    _enforce_user_scope(principal, pr.user.external_user_id)

    delivery = get_delivery_for_request(db, payment_request_id=pr.id)
    if delivery is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No delivery record exists for this payment request.")
    if effective_status(pr) != "paid":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Payment request is not paid.")

    delivery = deliver_credits_to_platform(db, pr=pr, delivery=delivery, settings=settings)
    return CreditDeliveryResponse.model_validate(delivery)


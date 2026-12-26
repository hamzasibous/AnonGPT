from __future__ import annotations

import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from decimal import Decimal

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.credit_delivery import CreditDelivery
from app.models.payment_request import PaymentRequest, PaymentRequestStatus
from app.models.payment_transaction import PaymentTransaction
from app.schemas.payment_transaction import PaymentWebhookRequest
from app.services.payment_requests import effective_status, mark_expired_if_needed


class PaymentProcessingError(ValueError):
    pass


class PaymentNotFound(PaymentProcessingError):
    pass


class PaymentConflict(PaymentProcessingError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def calculate_credits(*, amount: Decimal, credits_per_usd: Decimal) -> Decimal:
    # Deterministic calculation; keep as Decimal to avoid float drift.
    credits = (Decimal(amount) * Decimal(credits_per_usd)).quantize(Decimal('0.00000001'))
    # Normalize trailing zeros for nicer JSON/storage (e.g. 2500.00000000 -> 2500)
    return credits.normalize()


def _find_payment_request(db: Session, payload: PaymentWebhookRequest) -> PaymentRequest | None:
    if payload.payment_request_id:
        return db.scalar(select(PaymentRequest).where(PaymentRequest.id == payload.payment_request_id))
    if payload.payment_reference:
        return db.scalar(select(PaymentRequest).where(PaymentRequest.payment_reference == payload.payment_reference))
    return None


def get_delivery_for_request(db: Session, *, payment_request_id: str) -> CreditDelivery | None:
    return db.scalar(select(CreditDelivery).where(CreditDelivery.payment_request_id == payment_request_id))


def _get_or_create_delivery(db: Session, *, pr: PaymentRequest, credits_amount: Decimal) -> CreditDelivery:
    delivery = db.scalar(select(CreditDelivery).where(CreditDelivery.payment_request_id == pr.id))
    if delivery is not None:
        return delivery
    delivery = CreditDelivery(
        payment_request_id=pr.id,
        user_id=pr.user_id,
        credits_amount=credits_amount,
        status='pending',
        attempts=0,
    )
    db.add(delivery)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        delivery = db.scalar(select(CreditDelivery).where(CreditDelivery.payment_request_id == pr.id))
        if delivery is None:
            raise
    else:
        db.refresh(delivery)
    return delivery


def _delivery_signature(secret: str, payload: dict) -> str:
    body = json.dumps(payload, separators=(',', ':'), sort_keys=True, default=str).encode()
    ts = str(int(time.time()))
    canonical = f"{ts}.POST.{body.decode()}".encode()
    sig = hmac.new(secret.encode(), canonical, hashlib.sha256).hexdigest()
    return ts, sig


def deliver_credits_to_platform(
    db: Session,
    *,
    pr: PaymentRequest,
    delivery: CreditDelivery,
    settings: Settings,
) -> CreditDelivery:
    """Send credits to the anon gpt platform. Safe to retry.

    No-op (marked delivered-as-skipped pending) when no endpoint is configured.
    Uses payment_request_id/reference as idempotency key on the receiving side.
    """
    if delivery.status == 'delivered':
        return delivery

    if not settings.platform_credits_endpoint:
        # No platform endpoint configured yet: record as pending (not delivered) but no error.
        delivery.last_error = 'PLATFORM_CREDITS_ENDPOINT not configured; delivery deferred.'
        delivery.updated_at = _utcnow()
        db.add(delivery)
        db.commit()
        db.refresh(delivery)
        return delivery

    payload = {
        'event': 'credits.purchased',
        'payment_request_id': pr.id,
        'payment_reference': pr.payment_reference,
        'external_user_id': pr.user.external_user_id,
        'user_id': pr.user_id,
        'credits_amount': str(delivery.credits_amount),
        'amount': str(pr.amount),
        'currency': pr.currency,
        'idempotency_key': pr.payment_reference,
    }

    headers = {'Content-Type': 'application/json'}
    api_key = (settings.platform_credits_api_key or settings.platform_service_api_key).strip()
    if api_key:
        headers['X-Platform-Key'] = api_key
    if settings.platform_delivery_hmac_enabled:
        ts, sig = _delivery_signature(settings.platform_credits_hmac_secret, payload)
        headers['X-Platform-Timestamp'] = ts
        headers['X-Platform-Signature'] = sig

    delivery.attempts = (delivery.attempts or 0) + 1
    delivery.last_attempt_at = _utcnow()

    try:
        with httpx.Client(timeout=settings.platform_delivery_timeout_seconds) as client:
            resp = client.post(settings.platform_credits_endpoint, json=payload, headers=headers)
        if 200 <= resp.status_code < 300:
            delivery.status = 'delivered'
            delivery.delivered_at = _utcnow()
            delivery.last_error = None
        else:
            delivery.status = 'failed'
            delivery.last_error = f'Platform returned {resp.status_code}: {resp.text[:500]}'
    except Exception as exc:
        delivery.status = 'failed'
        delivery.last_error = str(exc)[:1000]

    db.add(delivery)
    db.commit()
    db.refresh(delivery)
    return delivery


def process_payment_webhook(
    db: Session,
    *,
    payload: PaymentWebhookRequest,
    settings: Settings,
) -> tuple[PaymentRequest, PaymentTransaction, CreditDelivery | None, bool, bool]:
    """Process an inbound payment confirmation.

    Returns (payment_request, transaction, delivery, duplicate, credited).

    Idempotency:
    - provider_tx_id is unique globally -> duplicate webhook is a no-op.
    - credit delivery is unique per payment_request and marked delivered once.
    """
    # Idempotency: existing tx means we've already processed this provider tx.
    existing = db.scalar(select(PaymentTransaction).where(PaymentTransaction.provider_tx_id == payload.provider_tx_id))
    if existing is not None:
        pr = db.scalar(select(PaymentRequest).where(PaymentRequest.id == existing.payment_request_id))
        if pr is None:
            raise PaymentNotFound('Payment request for existing transaction not found.')
        delivery = db.scalar(select(CreditDelivery).where(CreditDelivery.payment_request_id == pr.id))
        return pr, existing, delivery, True, bool(delivery and delivery.status == 'delivered')

    pr = _find_payment_request(db, payload)
    if pr is None:
        raise PaymentNotFound('Payment request not found (provide payment_reference or payment_request_id).')

    pr = mark_expired_if_needed(db, pr)
    status = effective_status(pr)
    if status in {PaymentRequestStatus.CANCELLED.value, PaymentRequestStatus.FAILED.value}:
        raise PaymentConflict(f'Payment request is {status} and cannot be processed.')
    if status == PaymentRequestStatus.EXPIRED.value:
        raise PaymentConflict('Payment request is expired.')
    if status == PaymentRequestStatus.PAID.value:
        # Already paid; allow tx record only if different tx? safer to reject to avoid confusion.
        raise PaymentConflict('Payment request is already paid.')

    if not payload.confirmed:
        # Record as processing observation without crediting.
        tx = PaymentTransaction(
            payment_request_id=pr.id,
            provider=payload.provider,
            provider_tx_id=payload.provider_tx_id,
            tx_hash=payload.tx_hash,
            amount=payload.amount,
            currency=payload.currency.upper(),
            confirmations=payload.confirmations,
            status='processing',
            raw_payload=payload.metadata,
        )
        pr.status = PaymentRequestStatus.PROCESSING.value
        db.add(tx)
        db.add(pr)
        db.commit()
        db.refresh(tx)
        db.refresh(pr)
        return pr, tx, None, False, False

    credits_amount = calculate_credits(amount=pr.amount, credits_per_usd=settings.credits_per_usd)

    tx = PaymentTransaction(
        payment_request_id=pr.id,
        provider=payload.provider,
        provider_tx_id=payload.provider_tx_id,
        tx_hash=payload.tx_hash,
        amount=payload.amount,
        currency=payload.currency.upper(),
        confirmations=payload.confirmations,
        status='confirmed',
        raw_payload=payload.metadata,
    )
    pr.status = PaymentRequestStatus.PAID.value
    pr.paid_at = _utcnow()
    pr.credits_amount = credits_amount

    db.add(tx)
    db.add(pr)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        # Race: tx may have been inserted concurrently.
        existing = db.scalar(select(PaymentTransaction).where(PaymentTransaction.provider_tx_id == payload.provider_tx_id))
        if existing is not None:
            pr2 = db.scalar(select(PaymentRequest).where(PaymentRequest.id == existing.payment_request_id))
            delivery = db.scalar(select(CreditDelivery).where(CreditDelivery.payment_request_id == existing.payment_request_id))
            return pr2, existing, delivery, True, bool(delivery and delivery.status == 'delivered')
        raise PaymentConflict('Could not record transaction.') from exc

    db.refresh(tx)
    db.refresh(pr)

    delivery = _get_or_create_delivery(db, pr=pr, credits_amount=credits_amount)
    delivery = deliver_credits_to_platform(db, pr=pr, delivery=delivery, settings=settings)
    db.refresh(pr)
    return pr, tx, delivery, False, delivery.status == 'delivered'


def process_manual_confirmation(
    db: Session,
    *,
    pr: PaymentRequest,
    provider: str,
    provider_tx_id: str,
    tx_hash: str | None,
    amount: Decimal | None,
    currency: str | None,
    confirmations: int | None,
    metadata: dict[str, str] | None,
    settings: Settings,
):
    """Confirm a known payment request (operator/platform action) with idempotency."""
    payload = PaymentWebhookRequest(
        provider=provider,
        provider_tx_id=provider_tx_id,
        tx_hash=tx_hash,
        payment_reference=pr.payment_reference,
        payment_request_id=pr.id,
        amount=amount if amount is not None else pr.amount,
        currency=currency or pr.currency,
        confirmations=confirmations,
        confirmed=True,
        metadata=metadata,
    )
    return process_payment_webhook(db, payload=payload, settings=settings)


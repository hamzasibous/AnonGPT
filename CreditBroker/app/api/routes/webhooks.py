from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit
from app.db.session import get_db
from app.schemas.payment_transaction import PaymentProcessingResponse, PaymentTransactionResponse, CreditDeliveryResponse, PaymentWebhookRequest
from app.services.payment_requests import effective_status
from app.services.payments import PaymentConflict, PaymentNotFound, process_payment_webhook

router = APIRouter(prefix="/v1/webhooks", tags=["webhooks"])


def _verify_webhook_secret(settings: Settings, provided: str | None) -> None:
    # If no secret configured, allow in dev/local only.
    if not settings.webhook_secret_configured:
        if settings.is_development:
            return
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail='Webhook secret is not configured.')
    if not provided or provided != settings.payment_webhook_secret:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid webhook secret.')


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


@router.post('/payments/crypto', response_model=PaymentProcessingResponse, dependencies=[Depends(rate_limit)])
def crypto_payment_webhook(
    payload: PaymentWebhookRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    x_webhook_secret: str | None = Header(default=None, alias='X-Webhook-Secret'),
) -> PaymentProcessingResponse:
    """Receive a crypto payment confirmation and credit the user.

    Security:
    - Requires `X-Webhook-Secret` when `PAYMENT_WEBHOOK_SECRET` is configured.
    - In production, webhook secret is mandatory.

    Matching/idempotency:
    - Match by `payment_reference` (preferred, single-wallet mode) or `payment_request_id`.
    - `provider_tx_id` is the idempotency key: duplicate notifications are safe (no double credit).
    """
    _verify_webhook_secret(settings, x_webhook_secret)
    try:
        pr, tx, delivery, duplicate, credited = process_payment_webhook(db, payload=payload, settings=settings)
    except PaymentNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PaymentConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return PaymentProcessingResponse(
        payment_request=_pr_dict(pr),
        transaction=PaymentTransactionResponse.model_validate(tx),
        delivery=CreditDeliveryResponse.model_validate(delivery) if delivery else None,
        duplicate=duplicate,
        credited=credited,
    )

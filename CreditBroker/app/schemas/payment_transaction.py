from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class PaymentWebhookRequest(BaseModel):
    """Inbound payment notification (from payment provider / watcher / manual).

    In single-wallet mode, `payment_reference` is required to match the deposit
    to a payment request (the user/platform includes it as the payment reference).
    """

    provider: str = Field(default="manual", max_length=64)
    provider_tx_id: str = Field(..., min_length=1, max_length=128, description="Unique provider/chain transaction ID (idempotency key).")
    tx_hash: str | None = Field(default=None, max_length=256)
    payment_reference: str | None = Field(default=None, max_length=40, description="Payment reference to match (preferred).")
    payment_request_id: str | None = Field(default=None, max_length=36, description="Direct payment request ID (alternative).")
    amount: Decimal = Field(..., gt=Decimal("0"), max_digits=18, decimal_places=8)
    currency: str = Field(default="USD", max_length=16)
    confirmations: int | None = Field(default=None, ge=0)
    confirmed: bool = Field(default=True, description="Whether the tx is considered confirmed.")
    metadata: dict[str, str] | None = None


class PaymentTransactionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    payment_request_id: str
    provider: str
    provider_tx_id: str
    tx_hash: str | None = None
    amount: Decimal
    currency: str
    confirmations: int | None = None
    status: str
    observed_at: datetime
    created_at: datetime


class CreditDeliveryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    payment_request_id: str
    user_id: str
    credits_amount: Decimal
    status: str
    attempts: int
    last_error: str | None = None
    last_attempt_at: datetime | None = None
    delivered_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ManualConfirmRequest(BaseModel):
    """Manually confirm a payment request (trusted platform/operator action).

    Use this when an operator/watcher has verified the on-chain deposit to the
    shared wallet and matched it to the payment reference.
    """

    provider: str = Field(default="manual", max_length=64)
    provider_tx_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique tx/reference ID for idempotency (use chain tx hash when available).",
    )
    tx_hash: str | None = Field(default=None, max_length=256)
    amount: Decimal | None = Field(
        default=None,
        gt=Decimal("0"),
        max_digits=18,
        decimal_places=8,
        description="Optional observed amount; defaults to the request amount.",
    )
    currency: str | None = Field(default=None, max_length=16)
    confirmations: int | None = Field(default=None, ge=0)
    metadata: dict[str, str] | None = None


class PaymentProcessingResponse(BaseModel):
    payment_request: dict
    transaction: PaymentTransactionResponse
    delivery: CreditDeliveryResponse | None = None
    duplicate: bool = False
    credited: bool = False

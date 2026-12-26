from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PaymentRequestStatusLiteral = Literal[
    "pending", "processing", "paid", "expired", "cancelled", "failed"
]


class PaymentRequestCreate(BaseModel):
    """Create a crypto payment request for a platform user."""

    external_user_id: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Platform (anon gpt) user ID the payment is for.",
        examples=["usr_12345"],
    )
    amount: Decimal = Field(
        ...,
        gt=Decimal("0"),
        max_digits=18,
        decimal_places=8,
        description="Credit purchase amount.",
        examples=["25.00"],
    )
    currency: str = Field(
        default="USD",
        min_length=3,
        max_length=8,
        description="Fiat currency code for the amount (e.g. USD).",
        examples=["USD"],
    )
    crypto_currency: str | None = Field(
        default=None,
        max_length=16,
        description="Requested cryptocurrency (e.g. USDT, BTC, ETH). Optional for now.",
        examples=["USDT"],
    )
    crypto_network: str | None = Field(
        default=None,
        max_length=32,
        description="Requested crypto network (e.g. TRC20, ERC20). Optional for now.",
        examples=["TRC20"],
    )
    platform_order_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional platform-side order/correlation ID.",
    )
    description: str | None = Field(
        default=None,
        max_length=500,
        description="Optional human-readable description.",
    )
    metadata: dict[str, str] | None = Field(
        default=None,
        description="Optional small string metadata map.",
    )
    expires_in_minutes: int | None = Field(
        default=None,
        ge=5,
        le=10080,
        description="Optional override for payment request lifetime in minutes.",
    )


class PaymentRequestStatusUpdate(BaseModel):
    """Admin/platform status transition for a payment request."""

    status: PaymentRequestStatusLiteral = Field(
        ...,
        description="New status. Allowed transitions are enforced by the server.",
    )
    reason: str | None = Field(
        default=None,
        max_length=500,
        description="Optional reason/note for the transition (audit).",
    )


class PaymentRequestResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    payment_reference: str
    user_id: str
    external_user_id: str = Field(
        description="Platform external user ID (resolved from the mapped user)."
    )
    platform: str = Field(description="Platform name the user belongs to.")

    amount: Decimal
    currency: str
    crypto_currency: str | None = None
    crypto_network: str | None = None
    wallet_address: str | None = Field(
        default=None,
        description="Deposit wallet address the user should send crypto to.",
    )

    status: PaymentRequestStatusLiteral
    platform_order_id: str | None = None
    description: str | None = None

    expires_at: datetime
    paid_at: datetime | None = None
    cancelled_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    is_expired: bool = Field(
        description="Computed: true when now >= expires_at (or status is expired)."
    )
    credits_amount: Decimal | None = Field(
        default=None,
        description="AI credits granted/pending for this payment (set when paid).",
    )


class PaymentRequestListResponse(BaseModel):
    items: list[PaymentRequestResponse]
    total: int

from decimal import Decimal
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Anon GPT Credit Broker API", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_debug: bool = Field(default=False, alias="APP_DEBUG")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://credit_broker:credit_broker@localhost:5432/credit_broker",
        alias="DATABASE_URL",
    )
    db_echo: bool = Field(default=False, alias="DB_ECHO")

    # Platform integration (service-to-service)
    # Shared secret used by the anon gpt platform to authenticate to this server.
    platform_service_api_key: str = Field(
        default="change-me-platform-service-key",
        alias="PLATFORM_SERVICE_API_KEY",
        min_length=16,
        description="Shared API key presented by the platform in X-Platform-Key.",
    )
    # Optional HMAC secret for request signing. When set, signed requests are verified.
    platform_hmac_secret: str = Field(
        default="",
        alias="PLATFORM_HMAC_SECRET",
        description=(
            "Optional HMAC-SHA256 secret. When non-empty, requests must include "
            "valid X-Platform-Timestamp and X-Platform-Signature headers."
        ),
    )
    platform_name: str = Field(
        default="anon-gpt",
        alias="PLATFORM_NAME",
        description="Canonical name of the upstream platform.",
    )
    platform_signature_max_age_seconds: int = Field(
        default=300,
        alias="PLATFORM_SIGNATURE_MAX_AGE_SECONDS",
        ge=30,
        le=3600,
        description="Max allowed clock skew/age for signed requests.",
    )

    # Payments
    payment_request_expiry_minutes: int = Field(
        default=60,
        alias="PAYMENT_REQUEST_EXPIRY_MINUTES",
        ge=5,
        le=10080,
        description="Default lifetime (minutes) for a payment request before it expires.",
    )
    payment_default_currency: str = Field(
        default="USD",
        alias="PAYMENT_DEFAULT_CURRENCY",
        min_length=3,
        max_length=8,
        description="Default fiat currency for credit purchase amounts.",
    )
    payment_deposit_wallet_address: str = Field(
        default="",
        alias="PAYMENT_DEPOSIT_WALLET_ADDRESS",
        description=(
            "Deposit wallet address users send crypto to. "
            "Returned on payment requests (single-wallet mode)."
        ),
    )
    payment_deposit_wallet_network: str = Field(
        default="",
        alias="PAYMENT_DEPOSIT_WALLET_NETWORK",
        description="Optional network label for the deposit wallet (e.g. TRC20, ERC20, BTC).",
    )

    # Pricing / credits
    credits_per_usd: Decimal = Field(
        default=Decimal("100"),
        alias="CREDITS_PER_USD",
        gt=Decimal("0"),
        description="How many AI credits are granted per 1 USD of paid amount.",
    )

    # Platform credit delivery (this server -> anon gpt platform)
    platform_credits_endpoint: str = Field(
        default="",
        alias="PLATFORM_CREDITS_ENDPOINT",
        description=(
            "Optional anon-gpt endpoint to notify when credits are purchased. "
            "When empty, delivery is recorded as pending/skipped."
        ),
    )
    platform_credits_api_key: str = Field(
        default="",
        alias="PLATFORM_CREDITS_API_KEY",
        description="API key used when calling the platform credits endpoint (X-Platform-Key).",
    )
    platform_credits_hmac_secret: str = Field(
        default="",
        alias="PLATFORM_CREDITS_HMAC_SECRET",
        description="Optional HMAC secret for signing outbound credit delivery requests.",
    )
    platform_delivery_timeout_seconds: int = Field(
        default=10,
        alias="PLATFORM_DELIVERY_TIMEOUT_SECONDS",
        ge=2,
        le=60,
    )

    # Webhook / inbound payment notifications
    payment_webhook_secret: str = Field(
        default="",
        alias="PAYMENT_WEBHOOK_SECRET",
        description="Shared secret for inbound payment webhooks (X-Webhook-Secret).",
    )

    # Basic abuse protection
    rate_limit_requests: int = Field(
        default=120,
        alias="RATE_LIMIT_REQUESTS",
        ge=10,
        le=10000,
        description="Max requests per window per client key.",
    )
    rate_limit_window_seconds: int = Field(
        default=60,
        alias="RATE_LIMIT_WINDOW_SECONDS",
        ge=1,
        le=3600,
    )

    @property
    def is_development(self) -> bool:
        return self.app_env.lower() in {"dev", "development", "local"}

    @property
    def hmac_signing_enabled(self) -> bool:
        return bool(self.platform_hmac_secret.strip())

    @property
    def platform_delivery_hmac_enabled(self) -> bool:
        return bool(self.platform_credits_hmac_secret.strip())

    @property
    def webhook_secret_configured(self) -> bool:
        return bool(self.payment_webhook_secret.strip())


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

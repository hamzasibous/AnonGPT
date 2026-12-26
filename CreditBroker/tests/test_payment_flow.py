import os
import sys

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Configure env before app imports
os.environ["DATABASE_URL"] = "sqlite+pysqlite:///:memory:"
os.environ["PLATFORM_SERVICE_API_KEY"] = "test-platform-key-1234567890"
os.environ["PLATFORM_HMAC_SECRET"] = ""
os.environ["APP_ENV"] = "development"
os.environ["PAYMENT_DEPOSIT_WALLET_ADDRESS"] = "TDepositWallet123456789"
os.environ["PAYMENT_DEPOSIT_WALLET_NETWORK"] = "TRC20"
os.environ["CREDITS_PER_USD"] = "100"
os.environ["PAYMENT_WEBHOOK_SECRET"] = "whsec_test"
os.environ["PLATFORM_CREDITS_ENDPOINT"] = "https://platform.example.internal/credits"
os.environ["PLATFORM_CREDITS_API_KEY"] = "platform-internal-key"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core import config, rate_limit  # noqa: E402
config.get_settings.cache_clear()
rate_limit._buckets.clear()

from app.db.base import Base  # noqa: E402
import app.models  # noqa: F401,E402
from app.db.session import get_db  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeResp:
    status_code = 200
    text = "ok"


class FakeClient:
    last = None

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def post(self, url, json=None, headers=None):
        FakeClient.last = {"url": url, "json": json, "headers": headers}
        return FakeResp()


httpx.Client = FakeClient


def make_client():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)
    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


H = {"X-Platform-Key": "test-platform-key-1234567890"}


def test_create_and_confirm_payment_is_idempotent():
    client = make_client()

    r = client.post("/v1/platform/users/resolve", json={"external_user_id": "usr_1"}, headers=H)
    assert r.status_code == 200

    r = client.post(
        "/v1/platform/payment-requests",
        json={"external_user_id": "usr_1", "amount": "25.00", "currency": "USD", "crypto_currency": "USDT"},
        headers=H,
    )
    assert r.status_code == 201
    pr = r.json()
    assert pr["wallet_address"] == "TDepositWallet123456789"
    assert pr["payment_reference"].startswith("PR-")

    wh = {
        "provider": "chain-watcher",
        "provider_tx_id": "txhash_abc_123",
        "tx_hash": "txhash_abc_123",
        "payment_reference": pr["payment_reference"],
        "amount": "25.00",
        "currency": "USDT",
        "confirmed": True,
    }
    r = client.post("/v1/webhooks/payments/crypto", json=wh, headers={"X-Webhook-Secret": "whsec_test"})
    assert r.status_code == 200
    body = r.json()
    assert body["duplicate"] is False
    assert body["credited"] is True
    assert body["payment_request"]["status"] == "paid"
    assert body["payment_request"]["credits_amount"] == "2500.00000000"
    assert body["delivery"]["status"] == "delivered"
    assert FakeClient.last["json"]["external_user_id"] == "usr_1"
    assert FakeClient.last["json"]["idempotency_key"] == pr["payment_reference"]

    # duplicate webhook must not double-credit
    r = client.post("/v1/webhooks/payments/crypto", json=wh, headers={"X-Webhook-Secret": "whsec_test"})
    assert r.status_code == 200
    body2 = r.json()
    assert body2["duplicate"] is True
    assert body2["credited"] is True


def test_webhook_requires_secret():
    client = make_client()
    r = client.post("/v1/webhooks/payments/crypto", json={"provider_tx_id": "x", "amount": "1"}, headers={"X-Webhook-Secret": "bad"})
    assert r.status_code == 401


def test_platform_auth_required():
    client = make_client()
    r = client.post("/v1/platform/payment-requests", json={"external_user_id": "usr_1", "amount": "10.00"})
    assert r.status_code == 401

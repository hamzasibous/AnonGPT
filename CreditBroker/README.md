# Anon GPT Credit Broker API (Phase 1 — Project foundation)

Server-side, backend-only foundation for the **Anon GPT Credit Broker** — a payment service that will allow users of the existing anon gpt platform to purchase AI API credits using cryptocurrency.

This phase delivers the runnable project foundation (FastAPI + PostgreSQL + SQLAlchemy + config + health check). Domain features (users/accounts integration, credit packages, crypto payments, credit delivery) come in later phases.

## Project structure

```text
CreditBroker/
├── app/
│   ├── api/
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── health.py          # Health-check endpoint
│   │   │   └── platform.py        # Platform integration (service-to-service)
│   │   ├── __init__.py
│   │   └── router.py              # Top-level API router
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py              # Environment/config management
│   │   └── security.py            # Platform API-key + HMAC verification
│   ├── db/
│   │   ├── __init__.py
│   │   ├── base.py                # SQLAlchemy declarative base
│   │   └── session.py             # Engine, session factory, FastAPI dependency
│   ├── models/
│   │   ├── __init__.py
│   │   └── user.py                # Platform user -> local broker user mapping
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── platform.py            # Pydantic schemas for platform endpoints
│   ├── services/
│   │   ├── __init__.py
│   │   └── platform_users.py      # Resolve/create user mapping logic
│   ├── __init__.py
│   └── main.py                    # FastAPI app factory / entrypoint
├── .env.example                   # Example environment variables
├── .gitignore
├── docker-compose.yml             # Local PostgreSQL service
├── README.md
└── requirements.txt
```

## Prerequisites

- Python 3.11+ (tested with Python 3.14 in this workspace)
- PostgreSQL 14+ (or Docker for the provided compose setup)

## Setup

### 1. Create and activate a virtual environment

```bash
cd CreditBroker
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` if your PostgreSQL credentials/host differ. The default expects:

- user: `credit_broker`
- password: `credit_broker`
- database: `credit_broker`
- host: `localhost:5432`

### 4. Start PostgreSQL (optional, via Docker)

```bash
docker compose up -d db
```

This starts a local PostgreSQL 16 instance with a persistent volume and a healthcheck.

## Run the API

From the `CreditBroker/` directory (with the virtualenv active and `.env` configured):

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:

- API root: http://localhost:8000
- Health check: http://localhost:8000/health
- Swagger UI: http://localhost:8000/docs
- OpenAPI schema: http://localhost:8000/openapi.json

## Health-check endpoint

`GET /health`

Example response (healthy):

```json
{
  "status": "ok",
  "service": "Anon GPT Credit Broker API",
  "version": "0.1.0",
  "environment": "development",
  "checks": {
    "database": "ok"
  }
}
```

The endpoint performs a lightweight `SELECT 1` against the configured database.
If the database is unreachable, the endpoint still responds but reports
`"status": "degraded"` and `"database": "unavailable"`.

## Phase 2 — Platform integration (how the anon gpt platform talks to this server)

This server is **backend-only**. It does not manage end-user logins. The anon gpt
platform is the source of truth for user identity and calls this server over a
trusted server-to-server channel.

### 1) How platform users are identified

- The platform identifies a user by its own **external user ID** (e.g. `usr_123`).
- This server stores a local `users` row with a stable internal UUID (`id`) mapped to
  `(platform, external_user_id)`.
- The mapping is created/resolved idempotently via the platform endpoint below.
- No platform passwords/sessions are stored here.

### 2) Service-to-service authentication

All `/v1/platform/*` endpoints require platform credentials:

- **Required:** `X-Platform-Key: <PLATFORM_SERVICE_API_KEY>`
- **Optional (recommended, defense-in-depth):** HMAC request signing. When
  `PLATFORM_HMAC_SECRET` is configured, requests must also include:
  - `X-Platform-Timestamp: <unix epoch seconds>`
  - `X-Platform-Signature: <hex hmac-sha256>`

Signature canonical string:

```text
{timestamp}.{METHOD}.{path}.{sha256(raw_body_hex)}
```

Example (conceptual): for `POST /v1/platform/users/resolve` the signature is
`HMAC_SHA256(secret, "1710000000.POST./v1/platform/users/resolve.<sha256(body)>")`.

The server rejects missing/invalid keys, invalid signatures, and stale timestamps
(`PLATFORM_SIGNATURE_MAX_AGE_SECONDS`, default 300s).

For extra safety, callers may also send `X-Platform-User-Id`; when present it must
match the user being resolved/requested.

### 3) Secure communication

- Deploy behind **HTTPS/TLS** only (platform -> broker). Do not send keys over plain HTTP.
- Keep `PLATFORM_SERVICE_API_KEY` / `PLATFORM_HMAC_SECRET` in server-side env/secrets
  (never in browser/mobile clients).
- Use a dedicated key per environment and rotate on compromise.
- Network-level restriction (allowlist the platform egress IP / private network) is
  recommended in addition to the API key/HMAC.

### 4) Platform endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/v1/platform/auth/verify` | platform key (+HMAC if enabled) | Verify integration/auth |
| `POST` | `/v1/platform/users/resolve` | platform key (+HMAC if enabled) | Idempotently resolve/create user mapping |
| `GET` | `/v1/platform/users/{external_user_id}` | platform key (+HMAC if enabled) | Fetch a mapped user |
| `POST` | `/v1/platform/payment-requests` | platform key (+HMAC if enabled) | Create a payment request (returns wallet + reference) |
| `GET` | `/v1/platform/payment-requests` | platform key (+HMAC if enabled) | List a user's payment requests |
| `GET` | `/v1/platform/payment-requests/{id}` | platform key (+HMAC if enabled) | Get a payment request by ID |
| `GET` | `/v1/platform/payment-requests/by-reference/{reference}` | platform key (+HMAC if enabled) | Get a payment request by reference |
| `POST` | `/v1/platform/payment-requests/{id}/status` | platform key (+HMAC if enabled) | Transition status (server-validated) |

#### Resolve/create a user mapping (idempotent)

Request (from anon gpt platform backend):

```bash
curl -X POST http://localhost:8000/v1/platform/users/resolve \
  -H "Content-Type: application/json" \
  -H "X-Platform-Key: $PLATFORM_SERVICE_API_KEY" \
  -d '{
    "external_user_id": "usr_12345",
    "email": "user@example.com",
    "display_name": "Alice",
    "metadata": {"plan": "free"}
  }'
```

Response:

```json
{
  "id": "2f5b8f4e-4df6-4e44-9e93-9e7a2db5c4d1",
  "platform": "anon-gpt",
  "external_user_id": "usr_12345",
  "email": "user@example.com",
  "display_name": "Alice",
  "is_active": true,
  "created_at": "2026-12-15T10:00:00Z",
  "updated_at": "2026-12-15T10:00:00Z"
}
```

The returned `id` is the internal Credit Broker user ID to use in later
payment/credit records.

## Phase 3 — Payment request management

The platform creates a payment request for a mapped user. The server generates a
**unique payment reference** and returns the configured **deposit wallet address**.
The intended simple flow is: *user sends crypto to the given wallet; the payment is
matched to the reference and credited* (matching/confirmation/credit delivery are
wired in later phases).

### Create a payment request

```bash
curl -X POST http://localhost:8000/v1/platform/payment-requests   -H "Content-Type: application/json"   -H "X-Platform-Key: $PLATFORM_SERVICE_API_KEY"   -d '{
    "external_user_id": "usr_12345",
    "amount": "25.00",
    "currency": "USD",
    "crypto_currency": "USDT"
  }'
```

Response (example):

```json
{
  "id": "...",
  "payment_reference": "PR-...-A1B2C3D4",
  "user_id": "...",
  "external_user_id": "usr_12345",
  "platform": "anon-gpt",
  "amount": "25.00000000",
  "currency": "USD",
  "crypto_currency": "USDT",
  "crypto_network": "TRC20",
  "wallet_address": "<configured deposit wallet>",
  "status": "pending",
  "expires_at": "2026-12-15T11:00:00Z",
  "is_expired": false
}
```

Notes:
- `payment_reference` is unique and is the handle used to match/track the payment.
- `wallet_address` comes from `PAYMENT_DEPOSIT_WALLET_ADDRESS` (single-wallet mode).
- Requests expire after `PAYMENT_REQUEST_EXPIRY_MINUTES` (default 60). Expired pending
  requests are reported as `expired` and can be transitioned explicitly.
- Status tracking is server-validated (`pending -> processing/paid/expired/cancelled/failed`;
  terminal states cannot transition further).
- The platform must resolve the user first (`/v1/platform/users/resolve`); requests are
  associated with the mapped platform user ID.

## Configuration

Configuration is managed with `pydantic-settings` in `app/core/config.py`.
Values are read from environment variables, with optional `.env` file support.

Key variables:

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Anon GPT Credit Broker API` | Service name |
| `APP_ENV` | `development` | Environment (`development`, `production`, etc.) |
| `APP_DEBUG` | `false` | FastAPI debug flag |
| `APP_VERSION` | `0.1.0` | API version |
| `HOST` | `0.0.0.0` | Bind host |
| `PORT` | `8000` | Bind port |
| `DATABASE_URL` | `postgresql+psycopg://...` | SQLAlchemy database URL |
| `DB_ECHO` | `false` | Log SQL statements |
| `PLATFORM_SERVICE_API_KEY` | (change-me) | Shared secret for platform->server auth |
| `PLATFORM_HMAC_SECRET` | empty | Optional HMAC signing secret (enables signature checks) |
| `PLATFORM_NAME` | `anon-gpt` | Canonical upstream platform name |
| `PLATFORM_SIGNATURE_MAX_AGE_SECONDS` | `300` | Max age/skew for signed requests |
| `PAYMENT_REQUEST_EXPIRY_MINUTES` | `60` | Default payment request lifetime |
| `PAYMENT_DEFAULT_CURRENCY` | `USD` | Default fiat amount currency |
| `PAYMENT_DEPOSIT_WALLET_ADDRESS` | empty | Deposit wallet address users pay to (single-wallet mode) |
| `PAYMENT_DEPOSIT_WALLET_NETWORK` | empty | Network label for the deposit wallet |
| `CREDITS_PER_USD` | `100` | AI credits granted per 1 USD paid |
| `PAYMENT_WEBHOOK_SECRET` | empty | Secret for inbound payment webhooks (`X-Webhook-Secret`) |
| `PLATFORM_CREDITS_ENDPOINT` | empty | anon gpt endpoint to notify for credit delivery |
| `PLATFORM_CREDITS_API_KEY` | empty | API key used for outbound credit delivery |
| `PLATFORM_CREDITS_HMAC_SECRET` | empty | Optional HMAC secret for outbound delivery signing |
| `PLATFORM_DELIVERY_TIMEOUT_SECONDS` | `10` | Timeout for outbound delivery calls |
| `RATE_LIMIT_REQUESTS` | `120` | Basic in-memory rate limit (requests/window) |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate limit window |

## Phases 5-7 — Payment processing, credit delivery, reliability (skeleton)

This implements the end-to-end flow for the single-wallet model:

1. Platform resolves user and creates a payment request (`/v1/platform/payment-requests`) -> gets `payment_reference` + deposit `wallet_address`.
2. User sends crypto to that wallet (out of band).
3. A watcher/provider (or operator) confirms the deposit **matched to the payment reference** by calling:
   - `POST /v1/webhooks/payments/crypto` (webhook, `X-Webhook-Secret`), or
   - `POST /v1/platform/payment-requests/{id}/confirm` (trusted platform/operator, platform-authenticated).
4. Server records the transaction, calculates credits (`amount * CREDITS_PER_USD`), marks request paid, and attempts to notify the anon gpt platform (`PLATFORM_CREDITS_ENDPOINT`) with the platform user ID + credits + idempotency key.
5. If delivery fails, retry with `POST /v1/platform/payment-requests/{id}/retry-delivery`.

**Safety/idempotency:** `provider_tx_id` is unique (duplicate confirmations are no-ops, no double credit). Credit delivery is unique per payment request and only marked delivered once. Webhooks require a secret outside development; basic in-memory rate limiting is enabled.

**Important (single-wallet matching):** because one wallet is shared, you must match deposits to `payment_reference` (or use a unique-address/unique-amount provider). The server enforces reference-based matching for the confirm/webhook endpoints.

## Notes / next phases

- Add migrations (Alembic) when the schema evolves (Phase 1 uses dev-time `create_all`).
- Plug in a real chain watcher/provider for the chosen network and an amount/reference matching rule.
- Move rate limiting/idempotency to a shared store (Redis) for multi-instance deployments.
- Add reconciliation jobs, audit log table, and automated tests.

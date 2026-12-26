from fastapi import APIRouter

from app.api.routes.health import router as health_router
from app.api.routes.platform import router as platform_router
from app.api.routes.payments import router as payments_router
from app.api.routes.webhooks import router as webhooks_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(platform_router)
api_router.include_router(payments_router)
api_router.include_router(webhooks_router)

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import get_settings
from app.db.session import get_engine

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """App lifespan: ensure ORM models are importable at startup.

    NOTE: Tables are created automatically only in development for convenience.
    Production deployments should use migrations (Alembic, next phase).
    """
    # Import models so metadata is fully registered.
    import app.models  # noqa: F401
    from app.db.base import Base

    if settings.is_development:
        # Safe convenience for local/dev; no-op if tables already exist.
        # Wrapped so the app can still boot for non-DB tasks (e.g. docs) when
        # a dev DB isn't running.
        try:
            Base.metadata.create_all(bind=get_engine())
        except Exception:
            pass
    yield


def create_app() -> FastAPI:
    """Application factory."""
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.app_debug,
        description=(
            "Backend-only payment service for the anon gpt platform. "
            "Allows platform users to purchase AI API credits using cryptocurrency. "
            "Platform-to-server endpoints require service authentication."
        ),
        lifespan=lifespan,
    )
    application.include_router(api_router)
    return application


app = create_app()

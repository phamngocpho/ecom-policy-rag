import logging

from fastapi import FastAPI

from ecom_rag.api.routes import router
from ecom_rag.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
    )
    app.include_router(router)
    return app


app = create_app()

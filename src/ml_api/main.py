from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from src.domain.exceptions import ModelNotLoadedError
from src.infrastructure.config import get_ml_api_config
from src.infrastructure.logger import setup_logger
from src.infrastructure.ml_model import SklearnMLPredictor
from src.services.prediction_service import InferenceService


def create_app() -> FastAPI:
    config = get_ml_api_config()
    logger = setup_logger("ml_api", config.log_level)
    predictor = SklearnMLPredictor(
        model_path=config.model_path,
        info_path=config.model_info_path,
    )
    inference_service = InferenceService(predictor=predictor, logger=logger)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            predictor.load()
            logger.info("ML model loaded from %s", config.model_path)
        except ModelNotLoadedError as exc:
            logger.error("Failed to load ML model on startup: %s", exc)
        yield

    app = FastAPI(title="Delivery Time ML API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> JSONResponse:
        if inference_service.is_healthy():
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"status": "ok"},
            )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable"},
        )

    return app


app = create_app()

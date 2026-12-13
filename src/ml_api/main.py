from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.domain.entities import OrderFeatures, WeatherType
from src.domain.exceptions import ModelNotLoadedError, ValidationError
from src.infrastructure.config import get_ml_api_config
from src.infrastructure.logger import setup_logger
from src.infrastructure.ml_model import SklearnMLPredictor
from src.services.prediction_service import InferenceService


class PredictRequest(BaseModel):
    items_count: int = Field(ge=1, le=50)
    has_hot_dishes: bool
    kitchen_load: int = Field(ge=0, le=200)
    is_peak_hour: bool
    distance_km: float = Field(ge=0.0, le=100.0)
    weather: WeatherType


class PredictResponse(BaseModel):
    predicted_minutes: float


class ModelInfoResponse(BaseModel):
    name: str
    version: str
    feature_types: dict[str, str]
    metrics: dict[str, float]


def create_app(inference_service: InferenceService | None = None) -> FastAPI:
    config = get_ml_api_config()
    logger = setup_logger("ml_api", config.log_level)

    predictor: SklearnMLPredictor | None = None
    if inference_service is None:
        predictor = SklearnMLPredictor(
            model_path=config.model_path,
            info_path=config.model_info_path,
        )
        service = InferenceService(predictor=predictor, logger=logger)
    else:
        service = inference_service

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if predictor is not None:
            try:
                predictor.load()
                logger.info("ML model loaded from %s", config.model_path)
            except ModelNotLoadedError as exc:
                logger.error("Failed to load ML model on startup: %s", exc)
        yield

    app = FastAPI(title="Delivery Time ML API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> JSONResponse:
        if service.is_healthy():
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"status": "ok"},
            )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable"},
        )

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        try:
            info = service.get_model_info()
        except ModelNotLoadedError as exc:
            logger.error("Model info requested while model is unavailable: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        return ModelInfoResponse(
            name=info.name,
            version=info.version,
            feature_types=info.feature_types,
            metrics=info.metrics,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        try:
            features = OrderFeatures(
                items_count=payload.items_count,
                has_hot_dishes=payload.has_hot_dishes,
                kitchen_load=payload.kitchen_load,
                is_peak_hour=payload.is_peak_hour,
                distance_km=payload.distance_km,
                weather=payload.weather,
            )
            result = service.predict(features)
        except ValidationError as exc:
            logger.error("Validation error during prediction: %s", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ModelNotLoadedError as exc:
            logger.error("Model unavailable during prediction: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        return PredictResponse(predicted_minutes=result.predicted_minutes)

    return app


app = create_app()

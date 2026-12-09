import logging

from src.domain.entities import (
    ModelInfo,
    OrderFeatures,
    PredictionRecord,
    PredictionResult,
)
from src.domain.interfaces import MLApiClient, MLPredictor, PredictionRepository


class InferenceService:
    """Use-cases for the FastAPI ML inference service."""

    def __init__(self, predictor: MLPredictor, logger: logging.Logger) -> None:
        self._predictor = predictor
        self._logger = logger

    def predict(self, features: OrderFeatures) -> PredictionResult:
        result = self._predictor.predict(features)
        self._logger.info(
            "Model prediction computed: predicted_minutes=%.2f, weather=%s, distance_km=%.2f",
            result.predicted_minutes,
            features.weather.value,
            features.distance_km,
        )
        return result

    def get_model_info(self) -> ModelInfo:
        return self._predictor.get_model_info()

    def is_healthy(self) -> bool:
        return self._predictor.is_ready()


class OrderPredictionService:
    """Use-cases for the Flask web application."""

    def __init__(
        self,
        ml_api_client: MLApiClient,
        prediction_repo: PredictionRepository,
        logger: logging.Logger,
    ) -> None:
        self._ml_api_client = ml_api_client
        self._prediction_repo = prediction_repo
        self._logger = logger

    def predict_and_save(self, user_id: int, features: OrderFeatures) -> PredictionRecord:
        result = self._ml_api_client.predict(features)
        record = self._prediction_repo.create(
            user_id=user_id,
            features=features,
            prediction_minutes=result.predicted_minutes,
        )
        self._logger.info(
            "Saved prediction record id=%s for user_id=%s (%.2f min)",
            record.id,
            user_id,
            record.prediction,
        )
        return record

    def get_user_history(self, user_id: int, limit: int = 50) -> list[PredictionRecord]:
        return self._prediction_repo.get_by_user_id(user_id=user_id, limit=limit)

    def get_model_info(self) -> ModelInfo:
        return self._ml_api_client.get_model_info()

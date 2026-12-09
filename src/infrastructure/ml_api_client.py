import logging

import httpx

from src.domain.entities import ModelInfo, OrderFeatures, PredictionResult
from src.domain.exceptions import PredictionServiceError


class HttpMLApiClient:
    def __init__(
        self,
        base_url: str,
        logger: logging.Logger,
        timeout: float = 5.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._logger = logger
        self._timeout = timeout

    def predict(self, features: OrderFeatures) -> PredictionResult:
        try:
            with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
                response = client.post("/predict", json=features.to_dict())
                response.raise_for_status()
                payload = response.json()
                return PredictionResult(predicted_minutes=float(payload["predicted_minutes"]))
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            self._logger.error("Failed to fetch prediction from ML API: %s", exc)
            raise PredictionServiceError("ML service is unavailable.") from exc

    def get_model_info(self) -> ModelInfo:
        try:
            with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
                response = client.get("/model-info")
                response.raise_for_status()
                payload = response.json()
                raw_features = payload.get("feature_types", {})
                raw_metrics = payload.get("metrics", {})
                return ModelInfo(
                    name=str(payload["name"]),
                    version=str(payload["version"]),
                    feature_types={str(k): str(v) for k, v in raw_features.items()},
                    metrics={str(k): float(v) for k, v in raw_metrics.items()},
                )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            self._logger.error("Failed to fetch model info from ML API: %s", exc)
            raise PredictionServiceError("ML service is unavailable.") from exc

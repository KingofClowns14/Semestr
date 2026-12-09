import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.domain.entities import ModelInfo, OrderFeatures, PredictionResult
from src.domain.exceptions import ModelNotLoadedError


class SklearnMLPredictor:
    def __init__(self, model_path: Path, info_path: Path) -> None:
        self._model_path = model_path
        self._info_path = info_path
        self._pipeline: Any = None
        self._model_info: ModelInfo | None = None

    def load(self) -> None:
        if not self._model_path.exists():
            raise ModelNotLoadedError(f"Model file not found: {self._model_path}")
        if not self._info_path.exists():
            raise ModelNotLoadedError(f"Model info file not found: {self._info_path}")

        self._pipeline = joblib.load(self._model_path)
        raw_info = json.loads(self._info_path.read_text(encoding="utf-8"))
        raw_features = raw_info.get("feature_types", {})
        raw_metrics = raw_info.get("metrics", {})

        self._model_info = ModelInfo(
            name=str(raw_info.get("name", "Delivery Time Regressor")),
            version=str(raw_info.get("version", "1.0.0")),
            feature_types={str(k): str(v) for k, v in raw_features.items()},
            metrics={str(k): float(v) for k, v in raw_metrics.items()},
        )

    def is_ready(self) -> bool:
        return self._pipeline is not None and self._model_info is not None

    def predict(self, features: OrderFeatures) -> PredictionResult:
        if self._pipeline is None:
            raise ModelNotLoadedError("ML model is not loaded.")

        row = np.array(
            [
                [
                    features.items_count,
                    int(features.has_hot_dishes),
                    features.kitchen_load,
                    int(features.is_peak_hour),
                    features.distance_km,
                    features.weather.value,
                ]
            ],
            dtype=object,
        )
        raw_prediction = self._pipeline.predict(row)
        minutes = max(1.0, round(float(raw_prediction[0]), 2))
        return PredictionResult(predicted_minutes=minutes)

    def get_model_info(self) -> ModelInfo:
        if self._model_info is None:
            raise ModelNotLoadedError("Model metadata is not loaded.")
        return self._model_info

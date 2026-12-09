import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

WEATHER_CATEGORIES = ["clear", "rain", "snow"]
MODEL_OUTPUT_PATH = Path("models/delivery_model.joblib")
INFO_OUTPUT_PATH = Path("models/model_info.json")


def generate_synthetic_dataset(
    n_samples: int = 15_000,
    seed: int = 42,
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.float64]]:
    rng = np.random.default_rng(seed)

    items_count = rng.integers(1, 51, size=n_samples)
    has_hot_dishes = rng.integers(0, 2, size=n_samples)
    kitchen_load = rng.integers(0, 201, size=n_samples)
    is_peak_hour = rng.integers(0, 2, size=n_samples)
    distance_km = np.round(rng.uniform(0.2, 100.0, size=n_samples), 2)
    weather_idx = rng.choice([0, 1, 2], size=n_samples, p=[0.6, 0.28, 0.12])
    weather = np.array([WEATHER_CATEGORIES[int(i)] for i in weather_idx], dtype=object)

    weather_base_delay = np.where(
        weather == "clear",
        0.0,
        np.where(weather == "rain", 5.0, 11.0),
    )
    weather_dist_coef = np.where(
        weather == "clear",
        0.0,
        np.where(weather == "rain", 0.35, 0.7),
    )

    noise = rng.normal(loc=0.0, scale=2.5, size=n_samples)
    target_minutes = (
        10.0
        + 1.6 * items_count
        + 7.0 * has_hot_dishes
        + 0.14 * kitchen_load
        + 8.5 * is_peak_hour
        + (2.2 + weather_dist_coef) * distance_km
        + weather_base_delay
        + noise
    )
    target_minutes = np.clip(target_minutes, 8.0, None).astype(np.float64)

    features = np.column_stack(
        [
            items_count,
            has_hot_dishes,
            kitchen_load,
            is_peak_hour,
            distance_km,
            weather,
        ]
    ).astype(object)
    return features, target_minutes


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [0, 1, 2, 3, 4]),
            (
                "weather",
                OneHotEncoder(
                    categories=[WEATHER_CATEGORIES],
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                [5],
            ),
        ]
    )
    regressor = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def train_and_save(
    model_path: Path = MODEL_OUTPUT_PATH,
    info_path: Path = INFO_OUTPUT_PATH,
) -> dict[str, Any]:
    x_data, y_data = generate_synthetic_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=0.2,
        random_state=42,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    mae = round(float(mean_absolute_error(y_test, y_pred)), 3)
    r2 = round(float(r2_score(y_test, y_pred)), 4)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    model_info: dict[str, Any] = {
        "name": "Food Delivery Time Regressor (HistGradientBoosting)",
        "version": "1.0.0",
        "feature_types": {
            "items_count": "int (1..50)",
            "has_hot_dishes": "bool",
            "kitchen_load": "int (0..200)",
            "is_peak_hour": "bool",
            "distance_km": "float (0.0..100.0)",
            "weather": "enum ('clear', 'rain', 'snow')",
        },
        "metrics": {
            "mae_minutes": mae,
            "r2_score": r2,
        },
    }
    info_path.write_text(json.dumps(model_info, indent=2), encoding="utf-8")
    return model_info


def main() -> None:
    info = train_and_save()
    print(f"Model saved to {MODEL_OUTPUT_PATH}")
    print(f"Metrics: {info['metrics']}")


if __name__ == "__main__":
    main()

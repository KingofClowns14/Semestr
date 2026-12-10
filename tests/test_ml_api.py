from pathlib import Path

from fastapi.testclient import TestClient
from scripts.train_model import train_and_save
from src.infrastructure.logger import setup_logger
from src.infrastructure.ml_model import SklearnMLPredictor
from src.ml_api.main import create_app
from src.services.prediction_service import InferenceService

from tests.fakes import FakeMLPredictor


def test_ml_api_health_model_info_and_predict() -> None:
    predictor = FakeMLPredictor(ready=True, predicted_minutes=33.7)
    service = InferenceService(predictor=predictor, logger=setup_logger("test_ml_api"))
    client = TestClient(create_app(inference_service=service))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    assert info_resp.json()["name"] == "Test Delivery Model"

    predict_resp = client.post(
        "/predict",
        json={
            "items_count": 4,
            "has_hot_dishes": True,
            "kitchen_load": 50,
            "is_peak_hour": True,
            "distance_km": 6.2,
            "weather": "rain",
        },
    )
    assert predict_resp.status_code == 200
    assert predict_resp.json() == {"predicted_minutes": 33.7}


def test_ml_api_validation_and_unavailable_model() -> None:
    predictor = FakeMLPredictor(ready=False)
    service = InferenceService(predictor=predictor, logger=setup_logger("test_ml_api_err"))
    client = TestClient(create_app(inference_service=service))

    assert client.get("/health").status_code == 503
    assert client.get("/model-info").status_code == 503

    bad_payload = {
        "items_count": 0,
        "has_hot_dishes": True,
        "kitchen_load": 50,
        "is_peak_hour": False,
        "distance_km": 3.0,
        "weather": "clear",
    }
    assert client.post("/predict", json=bad_payload).status_code == 422

    valid_payload = {**bad_payload, "items_count": 2}
    assert client.post("/predict", json=valid_payload).status_code == 503


def test_ml_api_with_real_trained_sklearn_pipeline(tmp_path: Path) -> None:
    model_path = tmp_path / "delivery_model.joblib"
    info_path = tmp_path / "model_info.json"
    train_and_save(model_path=model_path, info_path=info_path)

    predictor = SklearnMLPredictor(model_path=model_path, info_path=info_path)
    predictor.load()
    service = InferenceService(predictor=predictor, logger=setup_logger("test_real_ml"))
    client = TestClient(create_app(inference_service=service))

    response = client.post(
        "/predict",
        json={
            "items_count": 3,
            "has_hot_dishes": True,
            "kitchen_load": 0,
            "is_peak_hour": False,
            "distance_km": 4.2,
            "weather": "snow",
        },
    )
    assert response.status_code == 200
    predicted = response.json()["predicted_minutes"]
    assert isinstance(predicted, float)
    assert predicted >= 1.0

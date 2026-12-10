import pytest
from src.domain.entities import OrderFeatures, WeatherType
from src.domain.exceptions import (
    AuthenticationError,
    ModelNotLoadedError,
    PredictionServiceError,
    UserAlreadyExistsError,
    UserNotFoundError,
    ValidationError,
)
from src.infrastructure.logger import setup_logger
from src.infrastructure.security import WerkzeugPasswordHasher
from src.services.auth_service import AuthService
from src.services.prediction_service import InferenceService, OrderPredictionService

from tests.fakes import (
    FakeMLApiClient,
    FakeMLPredictor,
    FakePredictionRepository,
    FakeUserRepository,
)


def make_features(
    items_count: int = 3,
    kitchen_load: int = 25,
    distance_km: float = 4.5,
) -> OrderFeatures:
    return OrderFeatures(
        items_count=items_count,
        has_hot_dishes=True,
        kitchen_load=kitchen_load,
        is_peak_hour=False,
        distance_km=distance_km,
        weather=WeatherType.CLEAR,
    )


def test_order_features_valid_boundaries() -> None:
    low = make_features(items_count=1, kitchen_load=0, distance_km=0.0)
    high = make_features(items_count=50, kitchen_load=200, distance_km=100.0)
    assert low.items_count == 1
    assert high.distance_km == 100.0


@pytest.mark.parametrize(
    ("items_count", "kitchen_load", "distance_km"),
    [
        (0, 10, 5.0),
        (51, 10, 5.0),
        (2, -1, 5.0),
        (2, 201, 5.0),
        (2, 10, -0.1),
        (2, 10, 100.1),
    ],
)
def test_order_features_invalid_ranges_raise_validation_error(
    items_count: int,
    kitchen_load: int,
    distance_km: float,
) -> None:
    with pytest.raises(ValidationError):
        make_features(
            items_count=items_count,
            kitchen_load=kitchen_load,
            distance_km=distance_km,
        )


def test_auth_service_register_and_authenticate() -> None:
    service = AuthService(
        user_repo=FakeUserRepository(),
        password_hasher=WerkzeugPasswordHasher(),
        logger=setup_logger("test_auth"),
    )
    created = service.register("  alice  ", "secret123")
    assert created.id == 1
    assert created.username == "alice"
    assert created.hashed_password != "secret123"

    authenticated = service.authenticate("alice", "secret123")
    assert authenticated.id == created.id
    assert service.get_user_by_id(1).username == "alice"


def test_auth_service_register_validation_and_duplicate() -> None:
    service = AuthService(
        user_repo=FakeUserRepository(),
        password_hasher=WerkzeugPasswordHasher(),
        logger=setup_logger("test_auth_err"),
    )
    with pytest.raises(ValidationError):
        service.register("ab", "secret123")
    with pytest.raises(ValidationError):
        service.register("alice", "12345")

    service.register("alice", "secret123")
    with pytest.raises(UserAlreadyExistsError):
        service.register("alice", "secret123")


def test_auth_service_authentication_failures() -> None:
    service = AuthService(
        user_repo=FakeUserRepository(),
        password_hasher=WerkzeugPasswordHasher(),
        logger=setup_logger("test_auth_fail"),
    )
    service.register("bob", "password123")

    with pytest.raises(AuthenticationError):
        service.authenticate("bob", "wrong_pass")
    with pytest.raises(AuthenticationError):
        service.authenticate("unknown", "password123")
    with pytest.raises(AuthenticationError):
        service.authenticate("", "password123")
    with pytest.raises(UserNotFoundError):
        service.get_user_by_id(999)


def test_inference_service_ready_and_unavailable() -> None:
    predictor = FakeMLPredictor(ready=True, predicted_minutes=28.4)
    service = InferenceService(predictor=predictor, logger=setup_logger("test_inf"))

    assert service.is_healthy() is True
    assert service.predict(make_features()).predicted_minutes == 28.4
    assert service.get_model_info().name == "Test Delivery Model"

    predictor.ready = False
    assert service.is_healthy() is False
    with pytest.raises(ModelNotLoadedError):
        service.predict(make_features())
    with pytest.raises(ModelNotLoadedError):
        service.get_model_info()


def test_order_prediction_service_saves_history_and_handles_errors() -> None:
    client = FakeMLApiClient(available=True, predicted_minutes=41.2)
    repo = FakePredictionRepository()
    service = OrderPredictionService(
        ml_api_client=client,
        prediction_repo=repo,
        logger=setup_logger("test_order_pred"),
    )

    rec1 = service.predict_and_save(user_id=1, features=make_features(items_count=2))
    rec2 = service.predict_and_save(user_id=2, features=make_features(items_count=5))

    assert rec1.prediction == 41.2
    assert rec2.user_id == 2
    assert len(service.get_user_history(user_id=1)) == 1
    assert service.get_user_history(user_id=1)[0].input_data.items_count == 2
    assert service.get_model_info().version == "1.0.0"

    client.available = False
    with pytest.raises(PredictionServiceError):
        service.predict_and_save(user_id=1, features=make_features())
    assert len(service.get_user_history(user_id=1)) == 1

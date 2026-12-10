from src.domain.entities import (
    ModelInfo,
    OrderFeatures,
    PredictionRecord,
    PredictionResult,
    User,
)
from src.domain.exceptions import (
    ModelNotLoadedError,
    PredictionServiceError,
    UserAlreadyExistsError,
)


class FakeUserRepository:
    def __init__(self) -> None:
        self._users: dict[int, User] = {}
        self._next_id = 1

    def get_by_id(self, user_id: int) -> User | None:
        return self._users.get(user_id)

    def get_by_username(self, username: str) -> User | None:
        return next((u for u in self._users.values() if u.username == username), None)

    def create(self, username: str, hashed_password: str) -> User:
        if self.get_by_username(username) is not None:
            raise UserAlreadyExistsError(f"User '{username}' already exists.")
        user = User(id=self._next_id, username=username, hashed_password=hashed_password)
        self._users[self._next_id] = user
        self._next_id += 1
        return user


class FakePredictionRepository:
    def __init__(self) -> None:
        self._records: list[PredictionRecord] = []
        self._next_id = 1

    def create(
        self,
        user_id: int,
        features: OrderFeatures,
        prediction_minutes: float,
    ) -> PredictionRecord:
        record = PredictionRecord(
            id=self._next_id,
            user_id=user_id,
            input_data=features,
            prediction=prediction_minutes,
        )
        self._records.append(record)
        self._next_id += 1
        return record

    def get_by_user_id(self, user_id: int, limit: int = 50) -> list[PredictionRecord]:
        user_records = [r for r in self._records if r.user_id == user_id]
        return list(reversed(user_records))[:limit]


class FakeMLPredictor:
    def __init__(self, ready: bool = True, predicted_minutes: float = 35.5) -> None:
        self.ready = ready
        self.predicted_minutes = predicted_minutes
        self.info = ModelInfo(
            name="Test Delivery Model",
            version="1.0.0",
            feature_types={"items_count": "int (1..50)"},
            metrics={"mae_minutes": 2.5, "r2_score": 0.99},
        )

    def is_ready(self) -> bool:
        return self.ready

    def predict(self, features: OrderFeatures) -> PredictionResult:
        if not self.ready:
            raise ModelNotLoadedError("ML model is not loaded.")
        return PredictionResult(predicted_minutes=self.predicted_minutes)

    def get_model_info(self) -> ModelInfo:
        if not self.ready:
            raise ModelNotLoadedError("Model metadata is not loaded.")
        return self.info


class FakeMLApiClient:
    def __init__(self, available: bool = True, predicted_minutes: float = 42.0) -> None:
        self.available = available
        self.predicted_minutes = predicted_minutes
        self.info = ModelInfo(
            name="Test Delivery Model",
            version="1.0.0",
            feature_types={"items_count": "int (1..50)"},
            metrics={"mae_minutes": 2.5, "r2_score": 0.99},
        )

    def predict(self, features: OrderFeatures) -> PredictionResult:
        if not self.available:
            raise PredictionServiceError("ML service is unavailable.")
        return PredictionResult(predicted_minutes=self.predicted_minutes)

    def get_model_info(self) -> ModelInfo:
        if not self.available:
            raise PredictionServiceError("ML service is unavailable.")
        return self.info

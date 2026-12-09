from typing import Protocol

from src.domain.entities import (
    ModelInfo,
    OrderFeatures,
    PredictionRecord,
    PredictionResult,
    User,
)


class UserRepository(Protocol):
    def get_by_id(self, user_id: int) -> User | None: ...

    def get_by_username(self, username: str) -> User | None: ...

    def create(self, username: str, hashed_password: str) -> User: ...


class PredictionRepository(Protocol):
    def create(
        self,
        user_id: int,
        features: OrderFeatures,
        prediction_minutes: float,
    ) -> PredictionRecord: ...

    def get_by_user_id(self, user_id: int, limit: int = 50) -> list[PredictionRecord]: ...


class PasswordHasher(Protocol):
    def hash_password(self, raw_password: str) -> str: ...

    def verify_password(self, raw_password: str, hashed_password: str) -> bool: ...


class MLPredictor(Protocol):
    def predict(self, features: OrderFeatures) -> PredictionResult: ...

    def get_model_info(self) -> ModelInfo: ...

    def is_ready(self) -> bool: ...


class MLApiClient(Protocol):
    def predict(self, features: OrderFeatures) -> PredictionResult: ...

    def get_model_info(self) -> ModelInfo: ...

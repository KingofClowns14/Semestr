from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from src.domain.exceptions import ValidationError


class WeatherType(StrEnum):
    CLEAR = "clear"
    RAIN = "rain"
    SNOW = "snow"


@dataclass(frozen=True, slots=True)
class OrderFeatures:
    items_count: int
    has_hot_dishes: bool
    kitchen_load: int
    is_peak_hour: bool
    distance_km: float
    weather: WeatherType

    def __post_init__(self) -> None:
        if not 1 <= self.items_count <= 50:
            raise ValidationError("items_count must be between 1 and 50.")
        if not 0 <= self.kitchen_load <= 200:
            raise ValidationError("kitchen_load must be between 0 and 200.")
        if not 0.0 <= self.distance_km <= 100.0:
            raise ValidationError("distance_km must be between 0.0 and 100.0.")

    def to_dict(self) -> dict[str, int | float | bool | str]:
        return {
            "items_count": self.items_count,
            "has_hot_dishes": self.has_hot_dishes,
            "kitchen_load": self.kitchen_load,
            "is_peak_hour": self.is_peak_hour,
            "distance_km": self.distance_km,
            "weather": self.weather.value,
        }


@dataclass(frozen=True, slots=True)
class PredictionResult:
    predicted_minutes: float


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    version: str
    feature_types: dict[str, str]
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class User:
    id: int | None
    username: str
    hashed_password: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    id: int | None
    user_id: int
    input_data: OrderFeatures
    prediction: float
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

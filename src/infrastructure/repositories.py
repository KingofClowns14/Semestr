from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from src.domain.entities import OrderFeatures, PredictionRecord, User, WeatherType
from src.domain.exceptions import UserAlreadyExistsError
from src.infrastructure.database import PredictionORM, UserORM


class SqlAlchemyUserRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def get_by_id(self, user_id: int) -> User | None:
        with self._session_factory() as session:
            row = session.get(UserORM, user_id)
            return self._to_domain(row) if row is not None else None

    def get_by_username(self, username: str) -> User | None:
        with self._session_factory() as session:
            stmt = select(UserORM).where(UserORM.username == username)
            row = session.scalar(stmt)
            return self._to_domain(row) if row is not None else None

    def create(self, username: str, hashed_password: str) -> User:
        with self._session_factory() as session:
            row = UserORM(username=username, hashed_password=hashed_password)
            session.add(row)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise UserAlreadyExistsError(f"User '{username}' already exists.") from exc
            session.refresh(row)
            return self._to_domain(row)

    @staticmethod
    def _to_domain(row: UserORM) -> User:
        return User(
            id=row.id,
            username=row.username,
            hashed_password=row.hashed_password,
            created_at=row.created_at,
        )


class SqlAlchemyPredictionRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create(
        self,
        user_id: int,
        features: OrderFeatures,
        prediction_minutes: float,
    ) -> PredictionRecord:
        with self._session_factory() as session:
            row = PredictionORM(
                user_id=user_id,
                input_data=features.to_dict(),
                prediction=prediction_minutes,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._to_domain(row)

    def get_by_user_id(self, user_id: int, limit: int = 50) -> list[PredictionRecord]:
        with self._session_factory() as session:
            stmt = (
                select(PredictionORM)
                .where(PredictionORM.user_id == user_id)
                .order_by(PredictionORM.created_at.desc(), PredictionORM.id.desc())
                .limit(limit)
            )
            rows = session.scalars(stmt).all()
            return [self._to_domain(row) for row in rows]

    @staticmethod
    def _to_domain(row: PredictionORM) -> PredictionRecord:
        features = OrderFeatures(
            items_count=int(row.input_data["items_count"]),
            has_hot_dishes=bool(row.input_data["has_hot_dishes"]),
            kitchen_load=int(row.input_data["kitchen_load"]),
            is_peak_hour=bool(row.input_data["is_peak_hour"]),
            distance_km=float(row.input_data["distance_km"]),
            weather=WeatherType(str(row.input_data["weather"])),
        )
        return PredictionRecord(
            id=row.id,
            user_id=row.user_id,
            input_data=features,
            prediction=float(row.prediction),
            created_at=row.created_at,
        )

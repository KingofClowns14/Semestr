import logging

from src.domain.entities import User
from src.domain.exceptions import (
    AuthenticationError,
    UserAlreadyExistsError,
    UserNotFoundError,
    ValidationError,
)
from src.domain.interfaces import PasswordHasher, UserRepository


class AuthService:
    def __init__(
        self,
        user_repo: UserRepository,
        password_hasher: PasswordHasher,
        logger: logging.Logger,
    ) -> None:
        self._user_repo = user_repo
        self._password_hasher = password_hasher
        self._logger = logger

    def register(self, username: str, password: str) -> User:
        normalized_username = username.strip()
        if not 3 <= len(normalized_username) <= 64:
            raise ValidationError("Username must be between 3 and 64 characters.")
        if len(password) < 6:
            raise ValidationError("Password must be at least 6 characters long.")

        if self._user_repo.get_by_username(normalized_username) is not None:
            raise UserAlreadyExistsError(f"User '{normalized_username}' already exists.")

        hashed = self._password_hasher.hash_password(password)
        user = self._user_repo.create(username=normalized_username, hashed_password=hashed)
        self._logger.info("Registered new user: username=%s, id=%s", user.username, user.id)
        return user

    def authenticate(self, username: str, password: str) -> User:
        normalized_username = username.strip()
        if not normalized_username or not password:
            raise AuthenticationError("Username and password are required.")

        user = self._user_repo.get_by_username(normalized_username)
        if user is None or not self._password_hasher.verify_password(
            password, user.hashed_password
        ):
            self._logger.info("Failed authentication attempt for username=%s", normalized_username)
            raise AuthenticationError("Invalid username or password.")

        self._logger.info("User authenticated: username=%s, id=%s", user.username, user.id)
        return user

    def get_user_by_id(self, user_id: int) -> User:
        user = self._user_repo.get_by_id(user_id)
        if user is None:
            raise UserNotFoundError(f"User id={user_id} not found.")
        return user

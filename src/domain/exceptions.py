class DomainError(Exception):
    """Base exception for domain-level errors."""


class ValidationError(DomainError):
    """Raised when domain entity validation fails."""


class UserAlreadyExistsError(DomainError):
    """Raised when attempting to register an existing username."""


class AuthenticationError(DomainError):
    """Raised when username or password is invalid."""


class UserNotFoundError(DomainError):
    """Raised when a user cannot be found."""


class ModelNotLoadedError(DomainError):
    """Raised when ML model is unavailable for inference."""


class PredictionServiceError(DomainError):
    """Raised when calling the ML API fails."""

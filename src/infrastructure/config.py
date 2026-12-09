import os
from dataclasses import dataclass
from pathlib import Path


def load_env_file(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True, slots=True)
class DatabaseConfig:
    url: str


@dataclass(frozen=True, slots=True)
class MLApiConfig:
    model_path: Path
    model_info_path: Path
    log_level: str


@dataclass(frozen=True, slots=True)
class WebConfig:
    secret_key: str
    ml_api_url: str
    log_level: str


def get_database_config() -> DatabaseConfig:
    load_env_file()
    url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:postgres@localhost:5432/delivery_db",
    )
    return DatabaseConfig(url=url)


def get_ml_api_config() -> MLApiConfig:
    load_env_file()
    return MLApiConfig(
        model_path=Path(os.getenv("MODEL_PATH", "models/delivery_model.joblib")),
        model_info_path=Path(os.getenv("MODEL_INFO_PATH", "models/model_info.json")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


def get_web_config() -> WebConfig:
    load_env_file()
    return WebConfig(
        secret_key=os.getenv("FLASK_SECRET_KEY", "dev-insecure-change-me"),
        ml_api_url=os.getenv("ML_API_URL", "http://localhost:8000"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )

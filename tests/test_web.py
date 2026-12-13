from dataclasses import dataclass

from src.infrastructure.logger import setup_logger
from src.infrastructure.security import WerkzeugPasswordHasher
from src.services.auth_service import AuthService
from src.services.prediction_service import OrderPredictionService
from src.web.app import create_app

from tests.fakes import FakeMLApiClient, FakePredictionRepository, FakeUserRepository


@dataclass
class WebAppBundle:
    auth_service: AuthService
    prediction_service: OrderPredictionService
    prediction_repo: FakePredictionRepository
    ml_client: FakeMLApiClient


def build_web_bundle() -> WebAppBundle:
    logger = setup_logger("test_web")
    user_repo = FakeUserRepository()
    prediction_repo = FakePredictionRepository()
    ml_client = FakeMLApiClient(available=True, predicted_minutes=39.5)

    auth_service = AuthService(
        user_repo=user_repo,
        password_hasher=WerkzeugPasswordHasher(),
        logger=logger,
    )
    prediction_service = OrderPredictionService(
        ml_api_client=ml_client,
        prediction_repo=prediction_repo,
        logger=logger,
    )
    return WebAppBundle(
        auth_service=auth_service,
        prediction_service=prediction_service,
        prediction_repo=prediction_repo,
        ml_client=ml_client,
    )


def test_csrf_protection_enabled_by_default() -> None:
    bundle = build_web_bundle()
    app = create_app(
        auth_service=bundle.auth_service,
        prediction_service=bundle.prediction_service,
    )
    app.config["TESTING"] = True
    client = app.test_client()

    resp = client.post("/register", data={"username": "alice", "password": "secret123"})
    assert resp.status_code == 400


def test_protected_routes_redirect_when_unauthenticated() -> None:
    bundle = build_web_bundle()
    app = create_app(
        auth_service=bundle.auth_service,
        prediction_service=bundle.prediction_service,
    )
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    client = app.test_client()

    assert client.get("/predict").status_code == 302
    assert client.get("/history").status_code == 302


def test_full_user_flow_register_login_predict_history_logout() -> None:
    bundle = build_web_bundle()
    app = create_app(
        auth_service=bundle.auth_service,
        prediction_service=bundle.prediction_service,
    )
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    client = app.test_client()

    reg_resp = client.post(
        "/register",
        data={"username": "alice", "password": "secret123"},
        follow_redirects=False,
    )
    assert reg_resp.status_code == 302
    assert "/login" in reg_resp.headers["Location"]

    login_resp = client.post(
        "/login",
        data={"username": "alice", "password": "secret123"},
        follow_redirects=False,
    )
    assert login_resp.status_code == 302
    assert "/predict" in login_resp.headers["Location"]

    predict_resp = client.post(
        "/predict",
        data={
            "items_count": "4",
            "has_hot_dishes": "y",
            "kitchen_load": "0",
            "distance_km": "0.0",
            "weather": "clear",
        },
    )
    assert predict_resp.status_code == 200
    assert "39.5" in predict_resp.get_data(as_text=True)

    history_resp = client.get("/history")
    assert history_resp.status_code == 200
    history_html = history_resp.get_data(as_text=True)
    assert "39.5" in history_html
    assert "clear" in history_html

    logout_resp = client.post("/logout", follow_redirects=False)
    assert logout_resp.status_code == 302
    assert client.get("/predict").status_code == 302


def test_web_predict_handles_ml_api_outage() -> None:
    bundle = build_web_bundle()
    bundle.ml_client.available = False
    app = create_app(
        auth_service=bundle.auth_service,
        prediction_service=bundle.prediction_service,
    )
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    client = app.test_client()

    client.post("/register", data={"username": "bob", "password": "secret123"})
    client.post("/login", data={"username": "bob", "password": "secret123"})

    resp = client.post(
        "/predict",
        data={
            "items_count": "2",
            "kitchen_load": "20",
            "distance_km": "3.5",
            "weather": "rain",
        },
    )
    assert resp.status_code == 200
    assert len(bundle.prediction_repo.get_by_user_id(user_id=1)) == 0

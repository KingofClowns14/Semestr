from collections.abc import Callable
from functools import wraps

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    session,
    url_for,
)
from flask.typing import ResponseReturnValue
from flask_wtf.csrf import CSRFProtect

from src.domain.entities import ModelInfo, OrderFeatures, PredictionRecord, WeatherType
from src.domain.exceptions import (
    AuthenticationError,
    PredictionServiceError,
    UserAlreadyExistsError,
    UserNotFoundError,
    ValidationError,
)
from src.infrastructure.config import get_database_config, get_web_config
from src.infrastructure.database import create_session_factory
from src.infrastructure.logger import setup_logger
from src.infrastructure.ml_api_client import HttpMLApiClient
from src.infrastructure.repositories import (
    SqlAlchemyPredictionRepository,
    SqlAlchemyUserRepository,
)
from src.infrastructure.security import WerkzeugPasswordHasher
from src.services.auth_service import AuthService
from src.services.prediction_service import OrderPredictionService
from src.web.forms import LoginForm, PredictionForm, RegisterForm


def create_app(
    auth_service: AuthService | None = None,
    prediction_service: OrderPredictionService | None = None,
) -> Flask:
    web_config = get_web_config()
    db_config = get_database_config()
    logger = setup_logger("web", web_config.log_level)

    if auth_service is None or prediction_service is None:
        session_factory = create_session_factory(db_config.url)
        if auth_service is None:
            user_repo = SqlAlchemyUserRepository(session_factory)
            password_hasher = WerkzeugPasswordHasher()
            auth_svc = AuthService(
                user_repo=user_repo,
                password_hasher=password_hasher,
                logger=logger,
            )
        else:
            auth_svc = auth_service

        if prediction_service is None:
            prediction_repo = SqlAlchemyPredictionRepository(session_factory)
            ml_client = HttpMLApiClient(base_url=web_config.ml_api_url, logger=logger)
            prediction_svc = OrderPredictionService(
                ml_api_client=ml_client,
                prediction_repo=prediction_repo,
                logger=logger,
            )
        else:
            prediction_svc = prediction_service
    else:
        auth_svc = auth_service
        prediction_svc = prediction_service

    app = Flask(__name__)
    app.config["SECRET_KEY"] = web_config.secret_key
    CSRFProtect(app)
    logger.info("Flask web application initialized")

    def login_required[**P](
        view: Callable[P, ResponseReturnValue],
    ) -> Callable[P, ResponseReturnValue]:
        @wraps(view)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> ResponseReturnValue:
            raw_user_id = session.get("user_id")
            if not isinstance(raw_user_id, int):
                flash("Для доступа к странице необходимо войти в систему.", "warning")
                return redirect(url_for("login"))
            try:
                auth_svc.get_user_by_id(raw_user_id)
            except UserNotFoundError:
                session.clear()
                flash("Сессия устарела. Войдите снова.", "warning")
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped

    @app.get("/")
    def index() -> ResponseReturnValue:
        if isinstance(session.get("user_id"), int):
            return redirect(url_for("predict"))
        return redirect(url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register() -> ResponseReturnValue:
        if isinstance(session.get("user_id"), int):
            return redirect(url_for("predict"))

        form = RegisterForm()
        if form.validate_on_submit():
            username = form.username.data or ""
            password = form.password.data or ""
            try:
                auth_svc.register(username=username, password=password)
            except ValidationError as exc:
                logger.error("Registration validation error: %s", exc)
                flash(str(exc), "danger")
            except UserAlreadyExistsError:
                logger.error("Registration failed: username=%s already exists", username)
                flash("Пользователь с таким логином уже существует.", "danger")
            else:
                flash("Регистрация выполнена. Войдите в систему.", "success")
                return redirect(url_for("login"))

        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login() -> ResponseReturnValue:
        if isinstance(session.get("user_id"), int):
            return redirect(url_for("predict"))

        form = LoginForm()
        if form.validate_on_submit():
            username = form.username.data or ""
            password = form.password.data or ""
            try:
                user = auth_svc.authenticate(username=username, password=password)
            except AuthenticationError:
                flash("Неверный логин или пароль.", "danger")
            else:
                session.clear()
                session["user_id"] = user.id
                session["username"] = user.username
                flash("Вход выполнен успешно.", "success")
                return redirect(url_for("predict"))

        return render_template("login.html", form=form)

    @app.route("/logout", methods=["GET", "POST"])
    def logout() -> ResponseReturnValue:
        username = session.get("username")
        session.clear()
        if username is not None:
            logger.info("User logged out: username=%s", username)
        flash("Вы вышли из системы.", "info")
        return redirect(url_for("login"))

    @app.route("/predict", methods=["GET", "POST"])
    @login_required
    def predict() -> ResponseReturnValue:
        form = PredictionForm()
        prediction_record: PredictionRecord | None = None
        model_info: ModelInfo | None = None

        try:
            model_info = prediction_svc.get_model_info()
        except PredictionServiceError as exc:
            logger.error("Failed to load model info: %s", exc)
            flash("Не удалось получить информацию о модели от ML API.", "warning")

        if form.validate_on_submit():
            user_id = session["user_id"]
            if (
                form.items_count.data is None
                or form.kitchen_load.data is None
                or form.distance_km.data is None
                or form.weather.data is None
            ):
                flash("Заполните все обязательные поля.", "danger")
                return render_template(
                    "predict.html",
                    form=form,
                    prediction=prediction_record,
                    model_info=model_info,
                )

            try:
                features = OrderFeatures(
                    items_count=form.items_count.data,
                    has_hot_dishes=bool(form.has_hot_dishes.data),
                    kitchen_load=form.kitchen_load.data,
                    is_peak_hour=bool(form.is_peak_hour.data),
                    distance_km=form.distance_km.data,
                    weather=WeatherType(form.weather.data),
                )
                prediction_record = prediction_svc.predict_and_save(
                    user_id=int(user_id),
                    features=features,
                )
            except ValidationError as exc:
                logger.error("Prediction form domain validation failed: %s", exc)
                flash(str(exc), "danger")
            except PredictionServiceError as exc:
                logger.error("ML API prediction failed: %s", exc)
                flash("Сервис ML временно недоступен. Попробуйте позже.", "danger")
            else:
                flash("Прогноз успешно рассчитан.", "success")

        return render_template(
            "predict.html",
            form=form,
            prediction=prediction_record,
            model_info=model_info,
        )

    @app.get("/history")
    @login_required
    def history() -> ResponseReturnValue:
        user_id = int(session["user_id"])
        records = prediction_svc.get_user_history(user_id=user_id)
        return render_template("history.html", records=records)

    @app.get("/health")
    def health() -> tuple[Response, int]:
        return jsonify({"status": "ok"}), 200

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="0.0.0.0", port=5000)

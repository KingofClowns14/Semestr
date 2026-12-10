from flask import Flask, Response, jsonify, render_template
from flask_wtf.csrf import CSRFProtect

from src.infrastructure.config import get_database_config, get_web_config
from src.infrastructure.database import create_session_factory
from src.infrastructure.logger import setup_logger


def create_app() -> Flask:
    web_config = get_web_config()
    db_config = get_database_config()
    logger = setup_logger("web", web_config.log_level)

    app = Flask(__name__)
    app.config["SECRET_KEY"] = web_config.secret_key
    CSRFProtect(app)

    create_session_factory(db_config.url)
    logger.info("Flask web application initialized")

    @app.get("/")
    def index() -> str:
        return render_template("base.html")

    @app.get("/health")
    def health() -> tuple[Response, int]:
        return jsonify({"status": "ok"}), 200

    return app


if __name__ == "__main__":
    application = create_app()

    application.run(host="0.0.0.0", port=5000)

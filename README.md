# Сервис прогнозирования времени приготовления и доставки заказа

Веб-система для прогнозирования времени приготовления и доставки заказа (регрессия, минуты) на базе обученной модели машинного обучения. Приложение разделено на веб-интерфейс (**Flask**), сервис ML-инференса (**FastAPI**) и базу данных (**PostgreSQL**), объединённые в **Docker Compose**.

## Оглавление

1. [Стек технологий](#стек-технологий)
2. [Как работает программа](#как-работает-программа)
3. [Архитектура проекта](#архитектура-проекта)
4. [ML-модель и API](#ml-модель-и-api)
5. [Описание страниц интерфейса](#описание-страниц-интерфейса)
6. [Переменные окружения](#переменные-окружения)
7. [Запуск проекта](#запуск-проекта)
8. [Тестирование и проверка качества](#тестирование-и-проверка-качества)

____

## Стек технологий

- **Язык и пакеты:** Python 3.12+, uv (pyproject.toml, uv.lock)
- **Веб-приложение и UI:** Flask, Flask-WTF (формы и CSRF), Werkzeug (security), Bootstrap 5, Bootstrap Icons, шрифт Inter, кастомные CSS-стили и JS-скрипты (src/web/static/)
- **ML API:** FastAPI, Pydantic, Uvicorn, httpx
- **ML-модель:** scikit-learn (HistGradientBoostingRegressor + ColumnTransformer), joblib, numpy
- **БД и миграции:** PostgreSQL 16, SQLAlchemy 2, psycopg2-binary, Alembic
- **Качество и контейнеризация:** ruff, mypy (--strict), pytest, pre-commit, Docker, Docker Compose

[:arrow_up: Оглавление](#оглавление)
____

## Как работает программа

### Схема взаимодействия компонентов

```mermaid
flowchart LR
    U["Браузер пользователя"] -->|"HTTP :5000"| W["Flask Web App (src/web)"]
    W -->|"SQLAlchemy :5432"| DB[("PostgreSQL: users, predictions")]
    W -->|"POST /predict (:8000)"| API["FastAPI ML API (src/ml_api)"]
    API -->|"Sklearn Pipeline"| M["delivery_model.joblib"]
```

### Что происходит при старте и запросе

1. **Запуск контейнеров (docker compose up):**
    1. Поднимается **PostgreSQL (db)** и проходит healthcheck.
    2. Стартует **FastAPI (fastapi)**: если в томе /app/models нет файлов модели, автоматически запускается scripts/train_model.py, после чего модель загружается в память через lifespan.
    3. После готовности db и fastapi запускается **Flask (flask)**: применяет миграции alembic upgrade head и открывает веб-интерфейс.
2. **Работа пользователя на сайте:**
    1. **Регистрация и вход (/register, /login):** AuthService валидирует данные, хэширует и проверяет пароль через WerkzeugPasswordHasher, сохраняет пользователя в БД через SqlAlchemyUserRepository. Сессия хранится на стороне Flask, формы защищены CSRF.
    2. **Прогноз (/predict):** авторизованный пользователь заполняет 6 параметров заказа (вручную или с помощью синхронизированных ползунков и переключателей). Форма PredictionForm и сущность OrderFeatures проверяют диапазоны значений.
    3. **Инференс и сохранение:** OrderPredictionService отправляет параметры по HTTP через HttpMLApiClient на POST http://fastapi:8000/predict. Внутри второго контейнера InferenceService и SklearnMLPredictor вычисляют время доставки и возвращают JSON-ответ.
    4. **История (/history):** результат прогноза вместе с входными параметрами сохраняется в таблицу predictions (SqlAlchemyPredictionRepository) и отображается в личной истории пользователя с цветовыми бейджами статусов.

[:arrow_up: Оглавление](#оглавление)
____

## Архитектура проекта

Кодовая база разделена по принципам **Clean Architecture** и инверсии зависимостей: бизнес-логика в services/ общается с БД, сетью и scikit-learn только через Protocol-интерфейсы из domain/. Зависимости собираются в функциях create_app() (src/web/app.py и src/ml_api/main.py).

```text
├── alembic/                 # Конфигурация и миграции БД (0001_initial.py)
├── models/                  # Артефакты модели (delivery_model.joblib, model_info.json)
├── scripts/
│   └── train_model.py       # Генерация 15 000 синтетических заказов и обучение модели
├── src/
│   ├── domain/              # Сущности (OrderFeatures, User и др.), исключения, Protocol-интерфейсы
│   ├── services/            # Сценарии использования (AuthService, InferenceService, OrderPredictionService)
│   ├── infrastructure/      # SQLAlchemy-репозитории, SklearnMLPredictor, HttpMLApiClient, config, logger
│   ├── ml_api/              # FastAPI-приложение и Pydantic-схемы (main.py)
│   └── web/                 # Flask-маршруты, WTForms-формы, UI-шаблоны и статика (app.py, forms.py)
│       ├── static/          # Кастомные стили (css/style.css) и скрипты ползунков (js/main.js)
│       └── templates/       # HTML-шаблоны (base, login, register, predict, history)
├── tests/                   # Модульные, интеграционные тесты и fakes.py (pytest)
├── Dockerfile.fastapi
├── Dockerfile.flask
├── docker-compose.yml
└── pyproject.toml
```

[:arrow_up: Оглавление](#оглавление)
____

## ML-модель и API

Модель обучается скриптом scripts/train_model.py на синтетическом датасете (15 000 записей): числовые признаки проходят через StandardScaler, погода — через OneHotEncoder, предсказание строит HistGradientBoostingRegressor.

### Признаки заказа (OrderFeatures)

| Поле | Тип и ограничения | Описание |
| :--- | :--- | :--- |
| items_count | int (1..50) | Количество позиций в заказе |
| has_hot_dishes | bool | Наличие горячих блюд |
| kitchen_load | int (0..200) | Текущая загрузка кухни |
| is_peak_hour | bool | Признак часа пик |
| distance_km | float (0.0..100.0) | Расстояние доставки, км |
| weather | clear &#124; rain &#124; snow | Погодные условия |

### Эндпоинты ML API (http://localhost:8000)

- **GET /health** — готовность сервиса и модели (200 OK / 503 Service Unavailable)
- **GET /model-info** — метаданные модели (name, version, feature_types, metrics)
- **POST /predict** — принимает JSON с признаками, возвращает JSON вида {"predicted_minutes": 34.5}
- **GET /docs** — интерактивная документация Swagger UI

[:arrow_up: Оглавление](#оглавление)
____

## Описание страниц интерфейса
![Регистрация](screenshots/regist.png)

![Логирование](screenshots/login.png)

![Главная страница](screenshots/predict.png)

![История расчёта](screenshots/history.png)

Веб-приложение работает на http://localhost:5000. Интерфейс построен на едином базовом шаблоне base.html с контрастной навигационной панелью, подвалом, закрываемыми Flash-уведомлениями и кастомной темой оформления (style.css, main.js, Bootstrap 5 и Bootstrap Icons):

- **/register (Регистрация):** центрированная карточка с полями ввода и иконками, подсказками по требованиям (логин 3–64 символа, пароль от 6 символов), выводом ошибок валидации и CSRF-защитой.
- **/login (Вход):** центрированная карточка аутентификации по логину и паролю с сохранением идентификатора пользователя в сессии Flask.
- **/predict (Прогноз времени доставки):** защищённая страница (доступна только после входа). Разделена на двухколоночную сетку: слева — форма с двумя секциями (параметры заказа/кухни и дорожно-погодные условия), переключателями и интерактивными ползунками, синхронизированными с числовыми полями; справа — акцентная карточка итогового времени доставки в минутах.
- **/history (История запросов):** защищённая страница с адаптивной таблицей последних 50 прогнозов текущего пользователя (время расчёта, входные параметры с цветовыми бейджами для погоды, горячих блюд и часа пик, итоговый результат) и информативной заглушкой с переходом на /predict при пустой истории.
- **/logout (Выход):** CSRF-защищённая очистка сессии и перенаправление на страницу входа.

[:arrow_up: Оглавление](#оглавление)
____

## Переменные окружения

Настройки считываются из переменных окружения или локального файла .env (по шаблону .env.example). При отсутствии .env в Docker Compose используются значения по умолчанию для локального запуска.

| Переменная | Назначение | По умолчанию (Docker) |
| :--- | :--- | :--- |
| POSTGRES_USER | Пользователь PostgreSQL | postgres |
| POSTGRES_PASSWORD | Пароль PostgreSQL | postgres |
| POSTGRES_DB | Имя базы данных | delivery_db |
| DATABASE_URL | Строка подключения SQLAlchemy | postgresql+psycopg2://postgres:postgres@db:5432/delivery_db |
| FLASK_SECRET_KEY | Секретный ключ сессий и CSRF | dev-insecure-change-me *(заменить в .env)* |
| ML_API_URL | URL ML API для Flask | http://fastapi:8000 |
| MODEL_PATH | Путь к файлу модели | /app/models/delivery_model.joblib |
| MODEL_INFO_PATH | Путь к JSON-метаданным модели | /app/models/model_info.json |
| LOG_LEVEL | Уровень логирования | INFO |

[:arrow_up: Оглавление](#оглавление)
____

## Запуск проекта

### Через Docker Compose (основной способ)

- [X] Установить **Git** и **Docker** (Docker Desktop)
- [ ] Склонировать репозиторий и запустить контейнеры

```bash
# 1. Клонировать репозиторий и перейти в папку проекта
git clone https://github.com/KingofClowns14/Semestr.git
cd Semestr

# 2. (Опционально) создать .env для своих паролей и ключа Flask
cp .env.example .env

# 3. Собрать и запустить все сервисы
docker compose up --build
```

После старта:
- Веб-интерфейс: http://localhost:5000
- Документация ML API: http://localhost:8000/docs
- Остановка: docker compose down *(с полной очисткой БД и модели: docker compose down -v)*

> **Примечание:** если порты 5000, 8000 или 5432 уже заняты на компьютере другими программами, измените левый порт в секции ports файла docker-compose.yml.

### Локально без Docker (uv)

Требуются Python 3.12+, uv и запущенный PostgreSQL с базой delivery_db:

```bash
uv sync
uv run python scripts/train_model.py
uv run alembic upgrade head
uv run uvicorn src.ml_api.main:app --host 0.0.0.0 --port 8000
uv run flask --app src.web.app:create_app run --host 0.0.0.0 --port 5000
```

[:arrow_up: Оглавление](#оглавление)
____

## Тестирование и проверка качества

Набор тестов в каталоге tests/ использует in-memory заглушки из tests/fakes.py вместо PostgreSQL и сети, что позволяет быстро проверять логику локально:

- **Модульные тесты домена и сервисов:** граничная и некорректная валидация OrderFeatures, регистрация и вход в AuthService (хэширование пароля, проверка дубликатов, ошибки входа), работа InferenceService и OrderPredictionService (изоляция истории пользователей, отказ при недоступности ML API).
- **Интеграционные тесты Flask (app.test_client):** проверка CSRF-защиты, редиректы неавторизованных пользователей с /predict и /history, сквозной сценарий (регистрация, вход, прогноз, история, выход) и корректная обработка сбоя ML API.
- **Интеграционные тесты FastAPI (TestClient):** проверка эндпоинтов /health, /model-info и /predict (включая коды 422 и 503), а также сквозной тест с обучением и предсказанием на реальном пайплайне scikit-learn.

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src scripts tests
uv run pytest -v
uv run pre-commit run --all-files
```

:white_check_mark: Проект готов к запуску и проверке.

[:arrow_up: Оглавление](#оглавление)
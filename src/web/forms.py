from flask_wtf import FlaskForm
from wtforms import (
    BooleanField,
    FloatField,
    IntegerField,
    PasswordField,
    SelectField,
    StringField,
    SubmitField,
)
from wtforms.validators import DataRequired, InputRequired, Length, NumberRange

from src.domain.entities import WeatherType


class RegisterForm(FlaskForm):  # type: ignore[misc]
    username = StringField(
        "Логин",
        validators=[DataRequired(), Length(min=3, max=64)],
    )
    password = PasswordField(
        "Пароль",
        validators=[DataRequired(), Length(min=6)],
    )
    submit = SubmitField("Зарегистрироваться")


class LoginForm(FlaskForm):  # type: ignore[misc]
    username = StringField("Логин", validators=[DataRequired()])
    password = PasswordField("Пароль", validators=[DataRequired()])
    submit = SubmitField("Войти")


class PredictionForm(FlaskForm):  # type: ignore[misc]
    items_count = IntegerField(
        "Количество позиций (1–50)",
        validators=[InputRequired(), NumberRange(min=1, max=50)],
    )
    has_hot_dishes = BooleanField("Есть горячие блюда")
    kitchen_load = IntegerField(
        "Загрузка кухни (0–200)",
        validators=[InputRequired(), NumberRange(min=0, max=200)],
    )
    is_peak_hour = BooleanField("Час пик")
    distance_km = FloatField(
        "Расстояние доставки, км (0–100)",
        validators=[InputRequired(), NumberRange(min=0.0, max=100.0)],
    )
    weather = SelectField(
        "Погода",
        choices=[
            (WeatherType.CLEAR.value, "Ясно (clear)"),
            (WeatherType.RAIN.value, "Дождь (rain)"),
            (WeatherType.SNOW.value, "Снег (snow)"),
        ],
        validators=[DataRequired()],
    )
    submit = SubmitField("Рассчитать время")

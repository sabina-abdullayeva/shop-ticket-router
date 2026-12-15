"""Проверка ввода и inference. Общий код для сервиса и оценки."""
import re

MAX_CHARS = 1000


class InvalidText(ValueError):
    pass


def clean(text: str) -> str:
    """Убирает плейсхолдеры, email, телефоны и номера: они не помогают выбрать команду."""
    text = re.sub(r"\{\{.*?\}\}", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\(?\b\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b", " ", text)
    text = re.sub(r"\b(?=\w*\d)\w{5,}\b", " ", text)  # номера заказов и аккаунтов
    return re.sub(r"\s+", " ", text).strip().lower()


def validate_text(text: str) -> str:
    text = text.strip()
    if not text:
        raise InvalidText("Текст обращения пуст")
    if len(text) > MAX_CHARS:
        raise InvalidText(f"Текст длиннее {MAX_CHARS} символов")
    return text


def predict(bundle: dict, text: str) -> dict:
    text = validate_text(text)
    proba = bundle["pipeline"].predict_proba([clean(text)])[0]
    best = int(proba.argmax())
    confidence = float(proba[best])
    team = str(bundle["pipeline"].classes_[best])
    return {
        "team": team if confidence >= bundle["operator_threshold"] else "operator",
        "suggested_team": team,
        "confidence": round(confidence, 4),
    }

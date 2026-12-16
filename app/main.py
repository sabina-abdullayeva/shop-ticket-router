"""FastAPI-сервис: GET /health, GET /version, POST /predict."""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.model import InvalidText, predict

MAX_BODY_BYTES = 16_384  # 1000 символов в JSON занимают не больше 12 КБ
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("shop_ticket_router")
app = FastAPI(title="Shop Ticket Router")


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    team: str
    suggested_team: str
    confidence: float
    model_version: str
    request_id: str


@app.middleware("http")
async def limit_and_log(request: Request, call_next):
    """Ограничивает размер запроса и пишет одну строку лога на каждый /predict, включая ошибки."""
    if request.url.path != "/predict":
        return await call_next(request)
    started, state = perf_counter(), request.state
    state.request_id, state.info = uuid4().hex, {}
    size = request.headers.get("content-length", "")
    if not size.isdigit() or int(size) > MAX_BODY_BYTES:
        response = JSONResponse({"detail": "Запрос слишком большой или без Content-Length"}, 413)
    else:
        try:
            response = await call_next(request)
        except Exception as e:  # в лог идёт только тип ошибки: её текст может содержать обращение
            log.error("request_id=%s error=%s", state.request_id, type(e).__name__)
            response = JSONResponse({"detail": "Внутренняя ошибка", "request_id": state.request_id}, 500)
    response.headers["X-Request-ID"] = state.request_id
    # Сам текст обращения не логируем: в нём могут быть персональные данные.
    log.info("request_id=%s status=%d version=%s team=%s confidence=%s chars=%s ms=%.2f", state.request_id,
             response.status_code, *(state.info.get(k, "-") for k in ("version", "team", "confidence", "chars")),
             (perf_counter() - started) * 1000)
    return response


@lru_cache
def load_bundle() -> dict:
    path = Path(os.getenv("MODEL_PATH", "artifacts/published/current/model.joblib")).resolve()
    bundle, release = joblib.load(path), path.with_name("release.json")
    if release.exists():  # есть только у моделей, прошедших publish
        bundle["release_id"] = json.loads(release.read_text(encoding="utf-8"))["release_id"]
    return bundle


def get_bundle() -> dict:
    try:
        return load_bundle()
    except FileNotFoundError:
        raise HTTPException(503, "Модель не загружена")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version(bundle: dict = Depends(get_bundle)):
    return {"model_version": bundle["version"], "release_id": bundle.get("release_id"),
            "data_sha256": bundle["data_sha256"], "git_commit": os.getenv("GIT_COMMIT", "unknown")}


@app.post("/predict", response_model=PredictResponse)
def predict_route(body: PredictRequest, request: Request, bundle: dict = Depends(get_bundle)):
    state = request.state
    state.info.update(version=bundle.get("release_id", bundle["version"]), chars=len(body.text))
    try:
        result = predict(bundle, body.text)
    except InvalidText as e:
        raise HTTPException(422, {"message": str(e), "request_id": state.request_id})
    state.info.update(team=result["team"], confidence=result["confidence"])
    return {**result, "model_version": bundle["version"], "request_id": state.request_id}

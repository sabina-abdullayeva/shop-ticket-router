"""FastAPI-сервис: GET /health, GET /version, POST /predict."""
import logging
import os
from functools import lru_cache
from time import perf_counter
from uuid import uuid4

import joblib
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from app.model import InvalidText, predict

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


@lru_cache
def load_bundle() -> dict:
    return joblib.load(os.getenv("MODEL_PATH", "artifacts/published/current/model.joblib"))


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
    return {"model_version": bundle["version"], "data_sha256": bundle["data_sha256"]}


@app.post("/predict", response_model=PredictResponse)
def predict_route(body: PredictRequest, bundle: dict = Depends(get_bundle)):
    request_id, started, status, team = uuid4().hex, perf_counter(), "error", "-"
    try:
        result = predict(bundle, body.text)
        status, team = "ok", result["team"]
        return {**result, "model_version": bundle["version"], "request_id": request_id}
    except InvalidText as e:
        status = "invalid"
        raise HTTPException(422, {"message": str(e), "request_id": request_id})
    finally:
        # Сам текст обращения не логируем: в нём могут быть персональные данные.
        log.info("request_id=%s status=%s version=%s team=%s chars=%d ms=%.2f", request_id, status,
                 bundle["version"], team, len(body.text), (perf_counter() - started) * 1000)

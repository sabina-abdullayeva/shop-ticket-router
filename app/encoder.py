"""Эмбеддинги MiniLM через ONNX Runtime: CPU, без PyTorch."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data/minilm"


@lru_cache
def _load(folder: str):
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # до импорта: сервис ничего не отправляет наружу
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if not Path(folder, "model.onnx").exists() or not Path(folder, "tokenizer.json").exists():
        raise FileNotFoundError(f"Нет файлов MiniLM в {folder}. Запустите sh download.sh или задайте MINILM_DIR")
    tokenizer = Tokenizer.from_file(f"{folder}/tokenizer.json")
    tokenizer.enable_truncation(256)
    tokenizer.enable_padding()
    return tokenizer, ort.InferenceSession(f"{folder}/model.onnx", providers=["CPUExecutionProvider"])


class MiniLMEncoder(TransformerMixin, BaseEstimator):
    """В сохранённую модель веса не попадают, путь берётся из MINILM_DIR."""

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        tokenizer, session = _load(os.getenv("MINILM_DIR", str(DEFAULT_DIR)))
        texts, out = list(X), []
        for i in range(0, len(texts), 64):
            enc = tokenizer.encode_batch(texts[i:i + 64])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = session.run(None, {"input_ids": ids, "attention_mask": mask,
                                        "token_type_ids": np.zeros_like(ids)})[0]
            vec = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(vec / np.linalg.norm(vec, axis=1, keepdims=True))
        return np.vstack(out)

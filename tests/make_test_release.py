"""Крошечная модель без MiniLM для проверки образа в CI: python -m tests.make_test_release"""
import shutil
import tempfile
from pathlib import Path

from pipeline.steps import ROOT, publish
from tests.test_project import PARAMS, make_work

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        work = make_work(Path(tmp))
        # Качество учебной модели не проверяется, поэтому пороги нулевые. Настоящий gate идёт отдельным шагом CI.
        release = publish("hybrid", {k: 0.0 for k in PARAMS["gate"]}, work / "models", work / "reports", work / "out")
        shutil.rmtree(ROOT / "ci_release", ignore_errors=True)
        shutil.copytree(work / "out/releases" / release, ROOT / "ci_release")
    (ROOT / "data/minilm").mkdir(parents=True, exist_ok=True)  # Dockerfile копирует эту папку

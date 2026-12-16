"""Запись версии в MLflow и регистрация: python -m pipeline.track --version hybrid [--register] или --rollback"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import mlflow
import sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from app.model import predict
from app.registry_model import RouterModel
from pipeline.steps import EVAL, ROOT, gate_failures, load_params, sha256

EXPERIMENT = REGISTERED_NAME = "shop-ticket-router"
TRACE_EXAMPLES = ["Where is my parcel?", "I want to return these boots, wrong size", "What is the weather tomorrow?"]


def setup() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=os.getenv("MLFLOW_ARTIFACTS", (ROOT / "mlruns").as_uri()))
    mlflow.set_experiment(EXPERIMENT)


def code_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted([*ROOT.glob("app/*.py"), *ROOT.glob("pipeline/*.py"), ROOT / "params.yaml", ROOT / "requirements.txt"]):
        digest.update(path.relative_to(ROOT).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()


def git_commit() -> str:
    if shutil.which("git") is None:
        return "git-not-installed"

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode:
        return "not-in-git"
    return head.stdout.strip() + ("-dirty" if git("status", "--porcelain").stdout else "")


def log_version(version: str, params: dict, models: Path, reports: Path) -> dict:
    model_path, report_path = models / f"{version}.joblib", reports / f"{version}.json"
    bundle, report = joblib.load(model_path), json.loads(report_path.read_text(encoding="utf-8"))
    if report["data_sha256"] != bundle["data_sha256"]:
        sys.exit("Отчёт посчитан для другой модели. Повторите evaluate")
    base_path = reports / "baseline.json"
    baseline = json.loads(base_path.read_text(encoding="utf-8")) if version != "baseline" and base_path.exists() else None
    failures = gate_failures(report, params["gate"], baseline)
    uses_minilm = bool(bundle["params"].get("minilm"))
    tags = {
        "version": version, "gate": "blocked" if failures else "passed", "gate_failures": "; ".join(failures),
        "git_commit": git_commit(), "code_sha256": code_sha256(), "model_sha256": sha256(model_path),
        "train_sha256": report["data_sha256"], "test_sha256": report["test_sha256"],
        "eval_file": EVAL.name, "eval_sha256": report["eval_sha256"],
        "minilm_revision": params["data"]["sources"]["minilm"]["revision"] if uses_minilm else "not-used",
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        **{f"{name}_revision": s["revision"] for name, s in params["data"]["sources"].items() if name != "minilm"},
    }
    with mlflow.start_run(run_name=version, tags=tags) as run:
        mlflow.log_params({**bundle["params"], "seed": params["data"]["seed"],
                           "operator_threshold": bundle["operator_threshold"]})
        mlflow.log_metrics({k: v for k, v in report.items() if isinstance(v, float) and k != "operator_threshold"})
        for path in (report_path, reports / "dev_comparison.csv", reports / "style_comparison.csv",
                     ROOT / "params.yaml", ROOT / "requirements.txt", EVAL):
            if path.exists():
                mlflow.log_artifact(str(path), "inputs" if path.parent != reports else "evaluation")
        model = mlflow.pyfunc.log_model(
            name="model", python_model=RouterModel(), artifacts={"bundle": str(model_path)},
            code_paths=[str(ROOT / "app"), str(ROOT / "pipeline")],
            pip_requirements=str(ROOT / "requirements.txt"))
        for text in TRACE_EXAMPLES:  # только учебные фразы, без обращений клиентов
            with mlflow.start_span("predict") as span:
                span.set_inputs({"text": text})
                span.set_attributes({"model_version": version, "run_id": run.info.run_id,
                                     "model_sha256": tags["model_sha256"]})
                span.set_outputs(predict(bundle, text))
    return {"run_id": run.info.run_id, "model_uri": model.model_uri, "failures": failures, **tags}


def register(logged: dict) -> str:
    """Регистрирует версию и ставит алиас champion. Прежний champion получает алиас previous."""
    if logged["failures"]:
        sys.exit("Регистрация запрещена, gate не пройден: " + "; ".join(logged["failures"]))
    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(REGISTERED_NAME, "champion")
    except MlflowException:
        champion = None
    if champion and champion.tags.get("model_sha256") == logged["model_sha256"]:
        return champion.version  # та же модель: новую версию не создаём
    tags = {k: logged[k] for k in ("version", "model_sha256", "train_sha256", "eval_sha256", "code_sha256", "git_commit")}
    new = mlflow.register_model(logged["model_uri"], REGISTERED_NAME, tags=tags)
    if champion:
        client.set_registered_model_alias(REGISTERED_NAME, "previous", champion.version)
    client.set_registered_model_alias(REGISTERED_NAME, "champion", new.version)
    return new.version


def rollback() -> str:
    """Возвращает алиас champion предыдущей версии."""
    client = MlflowClient()
    try:
        old, new = (client.get_model_version_by_alias(REGISTERED_NAME, a).version for a in ("champion", "previous"))
    except MlflowException:
        sys.exit("В Registry нет предыдущей версии, откатываться некуда")
    client.set_registered_model_alias(REGISTERED_NAME, "champion", new)
    client.set_registered_model_alias(REGISTERED_NAME, "previous", old)
    return new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="hybrid")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    setup()
    if args.rollback:
        print(f"Registry: {REGISTERED_NAME} v{rollback()} @champion")
        return
    logged = log_version(args.version, load_params(), ROOT / "artifacts/models", ROOT / "artifacts/reports")
    print(f"{args.version}: run_id={logged['run_id']} gate={logged['gate']}")
    if args.register:
        print(f"Registry: {REGISTERED_NAME} v{register(logged)} @champion")


if __name__ == "__main__":
    main()

"""Шаги pipeline: python -m pipeline.steps {prepare,train,evaluate,validate,publish,rollback}"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml

from app.model import MAX_CHARS, InvalidText, predict
from pipeline.dataset import build
from pipeline.features import build_pipeline
from pipeline.metrics import pick_threshold, routing_metrics

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
EVAL = ROOT / "eval/eval_v2.csv"


def load_params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(params: dict, raw: Path, out: Path) -> None:
    files = ["abcd.json.gz", "bitext.csv", "clinc_train.parquet", "clinc_validation.parquet", "clinc_test.parquet"]
    missing = [f for f in files if not (raw / f).exists()]
    if missing:
        sys.exit(f"Нет файлов {missing} в {raw}. Запустите: sh download.sh")
    splits = build(raw, params)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(out / f"{name}.csv", index=False)
    write_json(out / "meta.json", {"raw_sha256": {f: sha256(raw / f) for f in files},
                                   "rows": {k: len(v) for k, v in splits.items()}})


def top_predictions(pipe, texts):
    proba = pipe.predict_proba(texts)
    return pipe.classes_[proba.argmax(1)], proba.max(1)


def train(params: dict, version: str, data: Path, models: Path) -> None:
    cfg, seed = params["models"][version], params["data"]["seed"]
    df, dev = pd.read_csv(data / "train.csv"), pd.read_csv(data / "dev.csv")
    labels = df["team"]
    if cfg.get("shuffle_labels"):
        labels = labels.sample(frac=1, random_state=seed).to_numpy()
    pipe = build_pipeline(cfg, seed).fit(df["text"], labels)
    threshold = pick_threshold(dev, *top_predictions(pipe, dev["text"]), params["target_routed_precision"])
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": version, "params": cfg, "pipeline": pipe, "operator_threshold": threshold,
                 "data_sha256": sha256(data / "train.csv")}, models / f"{version}.joblib")


def evaluate(version: str, data: Path, models: Path, reports: Path, eval_path: Path = EVAL) -> dict:
    model_path = models / f"{version}.joblib"
    if not model_path.exists():
        sys.exit(f"Нет модели {model_path}. Запустите: python -m pipeline.steps train --version {version}")
    bundle = joblib.load(model_path)
    if bundle["data_sha256"] != sha256(data / "train.csv"):
        sys.exit("Модель обучена на других данных. Повторите train")
    rows = []
    for case in pd.read_csv(eval_path, keep_default_na=False).to_dict("records"):
        text = "x" * (MAX_CHARS + 1) if case["text"] == "<TOO_LONG>" else case["text"]
        try:
            result = predict(bundle, text)
        except InvalidText:
            result = {"team": "reject", "suggested_team": None, "confidence": None}
        rows.append({**case, "actual": result["team"], "suggested": result["suggested_team"],
                     "confidence": result["confidence"], "correct": result["team"] == case["expected"]})
    valid = [r["correct"] for r in rows if r["kind"] != "invalid"]
    invalid = [r["correct"] for r in rows if r["kind"] == "invalid"]
    test = pd.read_csv(data / "test.csv")
    top, conf = top_predictions(bundle["pipeline"], test["text"])
    abcd = (test["source"] == "abcd").to_numpy()
    report = {
        "version": version, "model_sha256": sha256(model_path), "eval_sha256": sha256(eval_path), "test_sha256": sha256(data / "test.csv"),
        "data_sha256": bundle["data_sha256"], "operator_threshold": bundle["operator_threshold"],
        **routing_metrics(test, top, conf, bundle["operator_threshold"]),
        "case_accuracy": sum(valid) / len(valid), "invalid_rejected": sum(invalid) / len(invalid),
        "confusion": pd.crosstab(test["team"][abcd], top[abcd]).to_dict("index"),
        "cases": rows,
    }
    write_json(reports / f"{version}.json", report)
    return report


CHECKS = {"abcd_macro_f1": "min_abcd_macro_f1", "operator_recall": "min_operator_recall",
          "case_accuracy": "min_case_accuracy", "invalid_rejected": "min_invalid_rejected"}


def gate_failures(report: dict, gate: dict, baseline: dict | None = None) -> list[str]:
    """Пустой список означает, что версию можно выпускать."""
    failures = [f"{m} {report[m]:.3f} < {gate[g]}" for m, g in CHECKS.items() if report[m] < gate[g]]
    if baseline:
        if any(baseline[k] != report[k] for k in ("eval_sha256", "test_sha256")):
            failures.append("версии оценены на разных данных")
        elif report["abcd_macro_f1"] < baseline["abcd_macro_f1"]:
            failures.append(f"abcd_macro_f1 хуже baseline ({baseline['abcd_macro_f1']:.3f})")
    return failures


def check_gate(version: str, gate: dict, reports: Path) -> tuple[dict, list[str]]:
    """Читает отчёт версии и сравнивает её с порогами и baseline."""
    path, base = reports / f"{version}.json", reports / "baseline.json"
    if not path.exists():
        sys.exit(f"Нет отчёта {path}. Сначала запустите evaluate")
    report = json.loads(path.read_text(encoding="utf-8"))
    baseline = json.loads(base.read_text(encoding="utf-8")) if version != "baseline" and base.exists() else None
    return report, gate_failures(report, gate, baseline)


def switch_link(link: Path, target: str) -> None:
    """Меняет ссылку атомарно: сервис видит либо старую версию, либо новую."""
    tmp = link.with_name(link.name + ".tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, link)


def publish(version: str, gate: dict, models: Path, reports: Path, out: Path) -> str:
    """Выпускает модель в out/releases/<id> и переключает out/current. Повтор ничего не меняет."""
    report, failures = check_gate(version, gate, reports)  # не полагаемся на то, что validate уже запускали
    if failures:
        sys.exit("Публикация запрещена, gate не пройден: " + "; ".join(failures))
    model_path = models / f"{version}.joblib"
    digest = sha256(model_path)
    if report.get("model_sha256") != digest:
        sys.exit("Оценивали другой файл модели. Повторите evaluate")
    release_id = f"{version}-{digest[:12]}"
    target, current = out / "releases" / release_id, out / "current"
    if not target.exists():
        tmp = target.with_name(target.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)  # остаток прерванного запуска
        tmp.mkdir(parents=True)
        shutil.copyfile(model_path, tmp / "model.joblib")
        write_json(tmp / "release.json", {
            "release_id": release_id, "version": version, "published_at": datetime.now(timezone.utc).isoformat(),
            "gate": gate, "metrics": {m: report[m] for m in CHECKS},
            **{k: report[k] for k in ("model_sha256", "data_sha256", "test_sha256", "eval_sha256")}})
        tmp.rename(target)
    elif sha256(target / "model.joblib") != digest:
        sys.exit(f"Файл выпуска {release_id} повреждён")
    link = f"releases/{release_id}"
    active = os.readlink(current) if current.is_symlink() else None
    if active == link:
        print(f"PUBLISH: {release_id} уже выпущен, изменений нет")
        return release_id
    if active:
        switch_link(out / "previous", active)
    switch_link(current, link)
    print(f"PUBLISH: выпущен {release_id}")
    return release_id


def rollback(out: Path) -> str:
    """Меняет местами current и previous. Повторный вызов возвращает всё обратно."""
    current, previous = out / "current", out / "previous"
    if not previous.is_symlink():
        sys.exit("Предыдущего выпуска нет, откатываться некуда")
    release = json.loads((previous / "release.json").read_text(encoding="utf-8"))
    if sha256(previous / "model.joblib") != release["model_sha256"]:
        sys.exit(f"Файл выпуска {release['release_id']} повреждён")
    old, new = os.readlink(current), os.readlink(previous)
    switch_link(current, new)
    switch_link(previous, old)
    print(f"ROLLBACK: {Path(old).name} -> {Path(new).name}")
    return release["release_id"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "train", "evaluate", "validate", "publish", "rollback"])
    parser.add_argument("--version", default="hybrid")
    args = parser.parse_args()
    params = load_params()
    data, models, reports = ROOT / "data/processed", ROOT / "artifacts/models", ROOT / "artifacts/reports"
    if args.step == "prepare":
        prepare(params, RAW, data)
    elif args.step == "train":
        train(params, args.version, data, models)
    elif args.step == "evaluate":
        r = evaluate(args.version, data, models, reports)
        print(args.version, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
    elif args.step == "publish":
        publish(args.version, params["gate"], models, reports, ROOT / "artifacts/published")
    elif args.step == "rollback":
        rollback(ROOT / "artifacts/published")
    else:
        _, failures = check_gate(args.version, params["gate"], reports)
        print("GATE: " + ("BLOCKED: " + "; ".join(failures) if failures else "PASSED"))
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

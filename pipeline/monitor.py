"""Сводка по логам сервиса и сигналы: python -m pipeline.monitor logs/router.log [--release ID] [--labels labels.csv]

Метки приходят позже: сотрудник, закрывший обращение, указывает верную команду. Файл: request_id,team.
Код 1 означает, что порог нарушен и версию нужно разбирать или откатывать.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from pipeline.steps import load_params, write_json

LINE = re.compile(r"request_id=(?P<request_id>\w+) status=(?P<status>\d+) version=(?P<version>\S+) team=(?P<team>\S+) "
                  r"confidence=(?P<confidence>\S+) chars=(?P<chars>\S+) ms=(?P<ms>[\d.]+)")


def read_log(text: str) -> pd.DataFrame:
    df = pd.DataFrame([m.groupdict() for m in LINE.finditer(text)], columns=list(LINE.groupindex))
    df = df.drop_duplicates("request_id")
    return df.astype({"status": int, "ms": float}).assign(confidence=pd.to_numeric(df["confidence"], errors="coerce"))


def summarize(df: pd.DataFrame, limits: dict, labels: pd.DataFrame | None = None) -> dict:
    ok = df[df["status"] == 200]
    share = lambda mask: round(float(mask.mean()), 4) if len(mask) else 0.0  # noqa: E731
    out = {
        "requests": len(df), "statuses": {str(k): int(v) for k, v in df["status"].value_counts().items()},
        "server_error_rate": share(df["status"] >= 500), "rejected_input_rate": share(df["status"].between(400, 499)),
        "p50_ms": round(float(ok["ms"].median()), 1) if len(ok) else None,
        "p95_ms": round(float(ok["ms"].quantile(0.95)), 1) if len(ok) else None,
        "low_confidence_share": share(ok["confidence"] < limits["low_confidence"]),
        "operator_share": share(ok["team"] == "operator"),
        "teams": {k: int(v) for k, v in ok["team"].value_counts().items()},
    }
    alerts = []
    if out["server_error_rate"] > limits["max_server_error_rate"]:
        alerts.append(f"ошибки сервера {out['server_error_rate']:.1%}")
    if out["p95_ms"] is not None and out["p95_ms"] > limits["max_p95_ms"]:
        alerts.append(f"p95 {out['p95_ms']} мс")
    if out["low_confidence_share"] > limits["max_low_confidence_share"]:
        alerts.append(f"неуверенных ответов {out['low_confidence_share']:.1%}")
    if labels is not None:
        joined = ok.merge(labels.rename(columns={"team": "true_team"}), on="request_id")
        out["labels"] = len(joined)
        if len(joined) >= limits["min_labels"]:
            out["label_accuracy"] = share(joined["team"] == joined["true_team"])
            if out["label_accuracy"] < limits["min_label_accuracy"]:
                alerts.append(f"точность по меткам {out['label_accuracy']:.3f} < {limits['min_label_accuracy']}")
        else:
            out["label_accuracy"] = None  # меток мало, вывод делать рано
    return {**out, "alerts": alerts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--release", help="по умолчанию последняя версия в логе")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    df = read_log(args.log.read_text(encoding="utf-8", errors="replace"))
    known = df[df["version"] != "-"]
    if known.empty:
        sys.exit("В логе нет запросов к модели")
    release = args.release or known["version"].iloc[-1]
    # Запросы без версии (503, неверный JSON) относим к выбранному выпуску, если они шли вместе с ним
    span = known.index[known["version"] == release]
    if not len(span):
        sys.exit(f"В логе нет выпуска {release}")
    part = df.loc[span.min():span.max()]
    part = part[part["version"].isin([release, "-"])]
    report = {"release": release, **summarize(part, load_params()["monitoring"], pd.read_csv(args.labels) if args.labels else None)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        write_json(args.out, report)
    print("MONITOR: " + ("ALERT: " + "; ".join(report["alerts"]) if report["alerts"] else "OK"))
    sys.exit(1 if report["alerts"] else 0)


if __name__ == "__main__":
    main()

"""Учебный трафик для проверки мониторинга: python -m pipeline.replay [адрес] [файл меток]

150 обращений из dev (ABCD) и 48 ручных фраз другого стиля: так выглядит приход покупателей с новой манерой письма.
В файл пишутся только request_id и верная команда, как их прислала бы поддержка.
"""
import sys
from pathlib import Path

import httpx
import pandas as pd

from pipeline.steps import ROOT

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "logs/labels.csv")
    dev = pd.read_csv(ROOT / "data/processed/dev.csv")
    dev = dev[dev["source"] == "abcd"].sample(150, random_state=42)
    manual = pd.read_csv(ROOT / "eval/dev_v1.csv").rename(columns={"expected": "team"})
    traffic = pd.concat([dev[["text", "team"]], manual[["text", "team"]]]).sample(frac=1, random_state=42)
    labels = []
    with httpx.Client(base_url=url, timeout=30) as client:
        for row in traffic.itertuples():
            response = client.post("/predict", json={"text": row.text})
            response.raise_for_status()
            labels.append({"request_id": response.json()["request_id"], "team": row.team})
        for bad in ({"text": " "}, {"text": "x" * 1001}, {}):  # ошибки ввода тоже должны попасть в сводку
            client.post("/predict", json=bad)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).to_csv(out, index=False)
    print(f"Отправлено {len(traffic) + 3}, меток {len(labels)}: {out}")

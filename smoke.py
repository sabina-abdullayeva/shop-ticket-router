"""Smoke-test запущенного сервиса: python smoke.py [адрес] [ожидаемый выпуск]. Нужен только Python."""
import json
import sys
import time
import urllib.error
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
RELEASE = sys.argv[2] if len(sys.argv) > 2 else None


def call(path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def check(name: str, ok: bool, details) -> None:
    print("OK  " if ok else "FAIL", name, details)
    if not ok:
        sys.exit(1)


for _ in range(30):
    try:
        status, body = call("/health")
        break
    except (OSError, ValueError):  # контейнер ещё запускается
        time.sleep(1)
else:
    sys.exit(f"FAIL сервис {URL} не ответил за 30 секунд")
check("/health", status == 200, body)
status, body = call("/version")
check("/version", status == 200 and RELEASE in (None, body["release_id"]), body)
status, body = call("/predict", {"text": "where is my parcel"})
check("/predict", status == 200 and body["suggested_team"] == "delivery" and bool(body["request_id"]), body)
status, body = call("/predict", {"text": "   "})
check("/predict, пустой текст", status == 422, f"HTTP {status}")
print("SMOKE-TEST PASSED")

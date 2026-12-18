import pandas as pd

from pipeline.monitor import read_log, select_release, summarize
from pipeline.steps import load_params
from tests.test_project import client, work  # noqa: F401

LIMITS = {**load_params()["monitoring"], "min_labels": 2}
LOG = """2026-01-01 INFO request_id=a1 status=200 version=v1 team=orders confidence=0.95 chars=10 ms=5.00
INFO:     172.17.0.1 - "POST /predict HTTP/1.1" 200 OK
2026-01-01 INFO request_id=a2 status=200 version=v1 team=shop confidence=0.9 chars=10 ms=7.00
2026-01-01 INFO request_id=a3 status=422 version=v1 team=- confidence=- chars=0 ms=1.00
"""


def test_summary_and_labels():
    df = read_log(LOG)
    good = summarize(df, LIMITS, pd.DataFrame({"request_id": ["a1", "a2"], "team": ["orders", "shop"]}))
    assert good["requests"] == 3 and good["p50_ms"] == 6.0 and good["label_accuracy"] == 1.0 and good["action"] == "ok"
    bad = summarize(df, LIMITS, pd.DataFrame({"request_id": ["a1", "a2"], "team": ["orders", "refunds"]}))
    assert bad["label_accuracy"] == 0.5 and bad["action"] == "rollback"
    few = summarize(df, LIMITS, pd.DataFrame({"request_id": ["a1"], "team": ["shop"]}))
    assert few["label_accuracy"] is None and few["action"] == "ok"


def test_errors_and_latency_raise_alerts():
    bad = LOG.replace("status=422", "status=500").replace("ms=7.00", "ms=900.00").replace("0.95", "0.30")
    assert len(summarize(read_log(bad), LIMITS)["alerts"]) == 3


def test_low_confidence_is_not_a_rollback_reason():
    out = summarize(read_log(LOG.replace("0.95", "0.30")), LIMITS)
    assert out["action"] == "investigate"


def test_lines_without_version_belong_to_neighbour_release():
    other = LOG.replace("version=v1", "version=v2").replace("=a", "=b")
    df = read_log(LOG.replace("status=422 version=v1", "status=503 version=-") + other)
    part, _ = select_release(df, "v1")
    assert list(part["request_id"]) == ["a1", "a2", "a3"]
    assert select_release(df)[1] == "v2"


def test_service_log_is_parsed(client, caplog):  # noqa: F811
    with caplog.at_level("INFO"):
        request_id = client.post("/predict", json={"text": "track my refund"}).headers["X-Request-ID"]
        client.post("/predict", json={})
    df = read_log(caplog.text)
    assert df["request_id"].iloc[0] == request_id and list(df["status"]) == [200, 422]

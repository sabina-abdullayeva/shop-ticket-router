import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, get_bundle
from app.model import MAX_CHARS, clean
from pipeline.dataset import abcd_team, first_message
from pipeline.steps import EVAL, evaluate, gate_failures, load_params, train

PARAMS = load_params()
# В тестах без MiniLM: CI не скачивает модель.
PARAMS["models"]["hybrid"] = {**PARAMS["models"]["hybrid"], "minilm": False}
TEAMS = {"orders": "cancel my purchase", "delivery": "where is my parcel", "billing": "wrong charge on invoice",
         "refunds": "track my refund money", "account": "forgot login password", "shop": "jacket colour and price",
         "care": "complaint about staff", "operator": "weather forecast tomorrow"}


def make_work(tmp):
    """Путь train → evaluate на крошечных искусственных данных."""
    (tmp / "data").mkdir()
    for split, n in (("train", 20), ("dev", 5), ("test", 5)):
        rows = [{"text": f"{phrase} {split} {i}", "team": team, "intent": team,
                 "source": {"operator": "clinc", "care": "bitext"}.get(team, "abcd")}
                for team, phrase in TEAMS.items() for i in range(n)]
        pd.DataFrame(rows).to_csv(tmp / f"data/{split}.csv", index=False)
    for version in ("baseline", "hybrid", "broken"):
        train(PARAMS, version, tmp / "data", tmp / "models")
        evaluate(version, tmp / "data", tmp / "models", tmp / "reports")
    return tmp


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return make_work(tmp_path_factory.mktemp("work"))


@pytest.fixture
def client(work):
    bundle = joblib.load(work / "models/hybrid.joblib")
    app.dependency_overrides[get_bundle] = lambda: bundle
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_and_version(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json()["model_version"] == "hybrid"


def test_predict(client):
    r = client.post("/predict", json={"text": "track my refund"})
    assert r.status_code == 200
    body = r.json()
    assert body["suggested_team"] == "refunds"
    assert body["request_id"] and body["model_version"] == "hybrid"


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {"text": "x" * (MAX_CHARS + 1)}, {}])
def test_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_text_is_not_logged(client, caplog):
    with caplog.at_level("INFO"):
        client.post("/predict", json={"text": "my email is secret@example.com"})
    assert "request_id=" in caplog.text
    assert "secret@example.com" not in caplog.text


def test_invalid_eval_cases_are_rejected(work):
    assert json.loads((work / "reports/hybrid.json").read_text())["invalid_rejected"] == 1.0


def test_broken_model_is_blocked(work):
    good, broken = (json.loads((work / f"reports/{v}.json").read_text()) for v in ("hybrid", "broken"))
    assert broken["abcd_macro_f1"] < good["abcd_macro_f1"]
    assert gate_failures(broken, PARAMS["gate"], baseline=good)


def test_gate():
    good = {"abcd_macro_f1": 0.9, "operator_recall": 0.95, "case_accuracy": 0.9, "invalid_rejected": 1.0,
            "eval_sha256": "a", "test_sha256": "t"}
    gate = PARAMS["gate"]
    assert gate_failures(good, gate) == []
    for metric in ("abcd_macro_f1", "operator_recall", "case_accuracy", "invalid_rejected"):
        assert gate_failures({**good, metric: 0.5}, gate)
    assert gate_failures({**good, "abcd_macro_f1": 0.85}, gate, baseline=good)
    assert gate_failures(good, gate, baseline={**good, "eval_sha256": "b"})


def test_clean_removes_contacts_and_ids():
    text = clean("Order 3348917502, mail ann@shop.com, call (977) 625-2661, paid $27")
    assert not any(x in text for x in ("3348917502", "ann@", "625"))
    assert "$27" in text


def test_first_message_skips_greeting_and_name():
    conversation = {"scenario": {"personal": {"customer_name": "crystal minh", "username": "cminh730"}, "order": {}},
                    "original": [["agent", "Hi"], ["customer", "Hi!"], ["customer", "Username: cminh730"],
                                 ["customer", "I am Crystal Minh and I need to return my boots"]]}
    text = first_message(conversation)
    assert "return my boots" in text and "minh" not in text


def test_abcd_mapping():
    m, ex = PARAMS["abcd"], PARAMS["abcd_exclude"]
    assert abcd_team("storewide_query", "pricing_3", m, ex) == "delivery"  # точное имя важнее раздела
    assert abcd_team("storewide_query", "timing_1", m, ex) == "shop"
    assert abcd_team("storewide_query", "policy_2", m, ex) is None


def test_eval_set_shape():
    df = pd.read_csv(EVAL, keep_default_na=False)
    assert len(df) == 20 and df["id"].is_unique
    assert set(df["expected"]) == set(TEAMS) | {"reject"}

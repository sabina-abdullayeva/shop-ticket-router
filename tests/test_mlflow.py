"""Запись в MLflow и правила Registry на временной базе."""
import mlflow
import pytest
from mlflow import MlflowClient

from pipeline import track
from tests.test_project import PARAMS, work  # noqa: F401

LOOSE = {**PARAMS, "gate": {k: 0.0 for k in PARAMS["gate"]}}
STRICT = {**PARAMS, "gate": {k: 1.01 for k in PARAMS["gate"]}}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    monkeypatch.setenv("MLFLOW_ARTIFACTS", (tmp_path / "art").as_uri())
    track.setup()


def log(work, version, params):  # noqa: F811
    return track.log_version(version, params, work / "models", work / "reports")


def test_blocked_version_is_not_registered(work, store):  # noqa: F811
    with pytest.raises(SystemExit):
        track.register(log(work, "broken", STRICT))
    assert not MlflowClient().search_registered_models()


def test_register_repeat_and_previous(work, store):  # noqa: F811
    client, name = MlflowClient(), track.REGISTERED_NAME
    first = log(work, "baseline", LOOSE)
    run = client.get_run(first["run_id"])
    assert run.data.tags["model_sha256"] and "abcd_macro_f1" in run.data.metrics
    assert track.register(first) == track.register(log(work, "baseline", LOOSE))  # повтор без дубля
    assert len(client.search_model_versions(f"name='{name}'")) == 1
    second = track.register(log(work, "hybrid", LOOSE))
    assert client.get_model_version_by_alias(name, "champion").version == second
    assert client.get_model_version_by_alias(name, "previous").run_id == first["run_id"]
    assert int(track.rollback()) == 1
    assert client.get_model_version_by_alias(name, "previous").version == second
    assert track.rollback() == second
    loaded = mlflow.pyfunc.load_model(f"models:/{name}@champion")
    assert loaded.predict(["track my refund"])[0]["suggested_team"] == "refunds"

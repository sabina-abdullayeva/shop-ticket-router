"""Публикация: только после gate, без порчи результата при повторе."""
import json
import os
import shutil

import pytest

from pipeline.steps import publish, rollback
from tests.test_project import PARAMS, work  # noqa: F401

LOOSE = {k: 0.0 for k in PARAMS["gate"]}
STRICT = {k: 1.01 for k in PARAMS["gate"]}


@pytest.fixture
def dirs(work, tmp_path):  # noqa: F811
    for name in ("models", "reports"):
        shutil.copytree(work / name, tmp_path / name)
    return tmp_path / "models", tmp_path / "reports", tmp_path / "published"


def snapshot(out):
    return {str(p.relative_to(out)): (os.readlink(p) if p.is_symlink() else p.stat().st_mtime_ns)
            for p in out.rglob("*") if p.is_symlink() or p.is_file()}


def test_blocked_version_changes_nothing(dirs):
    *_, out = dirs
    with pytest.raises(SystemExit, match="gate"):
        publish("hybrid", STRICT, *dirs)
    assert not out.exists()
    publish("baseline", LOOSE, *dirs)
    before = snapshot(out)
    with pytest.raises(SystemExit, match="gate"):
        publish("broken", STRICT, *dirs)
    assert snapshot(out) == before


def test_repeat_is_idempotent_and_previous_is_kept(dirs):
    *_, out = dirs
    first = publish("baseline", LOOSE, *dirs)
    before = snapshot(out)
    assert publish("baseline", LOOSE, *dirs) == first
    assert snapshot(out) == before
    second = publish("hybrid", LOOSE, *dirs)
    assert json.loads((out / "current/release.json").read_text())["release_id"] == second
    assert json.loads((out / "previous/release.json").read_text())["release_id"] == first


def test_rollback(dirs):
    *_, out = dirs
    first = publish("baseline", LOOSE, *dirs)
    with pytest.raises(SystemExit, match="откатываться некуда"):
        rollback(out)
    second = publish("hybrid", LOOSE, *dirs)
    assert rollback(out) == first
    assert os.readlink(out / "previous") == f"releases/{second}"
    (out / "previous/model.joblib").write_bytes(b"broken")
    with pytest.raises(SystemExit, match="повреждён"):
        rollback(out)
    assert os.readlink(out / "current") == f"releases/{first}"


def test_model_changed_after_evaluate_is_not_published(dirs):
    models, _, out = dirs
    shutil.copyfile(models / "broken.joblib", models / "hybrid.joblib")
    with pytest.raises(SystemExit, match="другой файл"):
        publish("hybrid", LOOSE, *dirs)
    assert not out.exists()

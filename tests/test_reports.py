"""Сохранённые отчёты не правились вручную: метрики сходятся с матрицей ошибок и случаями."""
import json

import pytest

from pipeline.metrics import ABCD_TEAMS
from pipeline.steps import EVAL, ROOT, sha256


@pytest.mark.parametrize("version", ["baseline", "hybrid", "hybrid_c1", "light", "broken"])
def test_report_metrics_are_consistent(version):
    report = json.loads((ROOT / f"artifacts/reports/{version}.json").read_text(encoding="utf-8"))
    assert report["eval_sha256"] == sha256(EVAL), "набор изменился, повторите evaluate"
    m, f1 = report["confusion"], []
    for team in ABCD_TEAMS:
        hit, actual = m[team].get(team, 0), sum(m[team].values())
        predicted = sum(m[t].get(team, 0) for t in ABCD_TEAMS)
        f1.append(2 * hit / (actual + predicted))
    assert report["abcd_macro_f1"] == pytest.approx(sum(f1) / len(f1))
    for metric, invalid in (("case_accuracy", False), ("invalid_rejected", True)):
        correct = [c["actual"] == c["expected"] for c in report["cases"] if (c["kind"] == "invalid") == invalid]
        assert report[metric] == pytest.approx(sum(correct) / len(correct))

import json
import math
from types import SimpleNamespace

import pytest

from evals.harness import load_goldens, print_summary, summarize_by_metric
from tests.conftest import eval_result, metric_data


def test_load_goldens_reads_json(tmp_path):
    path = tmp_path / "g.json"
    path.write_text(json.dumps([{"query": "q1"}, {"query": "q2"}]))
    assert load_goldens(path) == [{"query": "q1"}, {"query": "q2"}]


def test_summarize_keeps_metrics_separate():
    result = eval_result(
        [metric_data("Faithfulness", 0.9, True), metric_data("Answer Relevancy", 0.4, False)],
        [metric_data("Faithfulness", 0.5, False), metric_data("Answer Relevancy", 0.8, True)],
    )
    s = summarize_by_metric(result)

    assert set(s) == {"Faithfulness", "Answer Relevancy"}
    f = s["Faithfulness"]
    assert f["n"] == 2
    assert f["pass_rate"] == 50.0
    assert f["avg_score"] == pytest.approx(0.7)
    assert f["min_score"] == 0.5
    assert f["max_score"] == 0.9


def test_summarize_uses_success_flag_not_score_direction():
    # Toxicity: a LOW score passes. The summary must trust `success`, not score.
    result = eval_result([metric_data("Toxicity", 0.0, True)], [metric_data("Toxicity", 0.9, False)])
    assert summarize_by_metric(result)["Toxicity"]["pass_rate"] == 50.0


def test_summarize_accepts_bare_list_and_legacy_metrics_attr():
    legacy = [SimpleNamespace(metrics=[metric_data("Recall", 1.0, True)])]
    s = summarize_by_metric(legacy)
    assert s["Recall"] == {"n": 1, "pass_rate": 100.0, "avg_score": 1.0,
                           "min_score": 1.0, "max_score": 1.0}


def test_summarize_handles_missing_scores():
    s = summarize_by_metric(eval_result([metric_data("Errored", None, False)]))
    assert s["Errored"]["n"] == 1
    assert s["Errored"]["pass_rate"] == 0.0
    assert math.isnan(s["Errored"]["avg_score"])


def test_summarize_empty_result():
    assert summarize_by_metric(SimpleNamespace(test_results=[])) == {}
    assert summarize_by_metric(None) == {}


def test_print_summary_handles_nan(capsys):
    print_summary("t", {"m": {"n": 0, "pass_rate": 0.0, "avg_score": float("nan")}})
    assert "avg=nan" in capsys.readouterr().out

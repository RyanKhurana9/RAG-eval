import json

import pytest

from evals import run_suite as rs
from tests.conftest import FakePipeline


def test_slug():
    assert rs._slug("  Contextual Recall ") == "contextual_recall"


def test_flatten_nested():
    out = rs.flatten_nested("retriever", {"Contextual Recall": {"pass_rate": 50.0, "n": 4}})
    assert out == {"retriever.contextual_recall.pass_rate": 50.0, "retriever.contextual_recall.n": 4}


def test_prefix_flat():
    assert rs.prefix_flat("ops", {"latency.e2e_p95_ms": 1.0}) == {"ops.latency.e2e_p95_ms": 1.0}


def test_build_metadata():
    meta = rs.build_metadata("k=10")
    assert meta["label"] == "k=10"
    assert set(meta) >= {"created_at", "git_sha", "prompt_hash"}
    assert len(meta["prompt_hash"]) == 12      # generator prompt is importable and hashed


def test_write_snapshot_creates_dirs(tmp_path):
    path = tmp_path / "nested" / "snap.json"
    rs.write_snapshot({"metadata": {}, "metrics": {"b": 1, "a": 2}}, str(path))
    assert json.loads(path.read_text())["metrics"] == {"a": 2, "b": 1}


@pytest.fixture
def stubbed_suite(monkeypatch):
    """Replace every eval with a canned result so run_suite's wiring is testable."""
    pipe = FakePipeline()
    seen = {}

    def quality(name):
        def run(*args):
            seen[name] = args
            return {"Some Metric": {"pass_rate": 80.0, "avg_score": 0.8, "n": 5}}
        return run

    monkeypatch.setattr(rs, "RagPipeline", lambda: pipe)
    monkeypatch.setattr(rs.eval_retriever, "run", quality("retriever"))
    monkeypatch.setattr(rs.eval_generator, "run", quality("generator"))
    monkeypatch.setattr(rs.eval_rag_pipeline, "run", quality("pipeline"))
    monkeypatch.setattr(rs.eval_application, "run", quality("application"))
    monkeypatch.setattr(rs.eval_safety, "run_safety", lambda rag, verbose: {
        "scope.avg_score": 0.9, "scope.pass_rate": 90.0, "toxicity.avg_score": 0.99})
    monkeypatch.setattr(rs.eval_ops, "run_ops", lambda rag, verbose: {
        "latency.e2e_p95_ms": 1500.0, "latency.e2e_p50_ms": 900.0,
        "cost.budget_pass": True, "reliability.success_rate": 100.0})
    return pipe, seen


def test_run_suite_injects_one_pipeline(stubbed_suite):
    pipe, seen = stubbed_suite
    rs.run_suite(quiet=True)
    assert seen["retriever"] == (pipe.retriever,)   # same retriever the pipeline uses
    assert seen["pipeline"] == (pipe,)
    assert seen["application"] == (pipe,)
    assert seen["generator"] == ()


def test_run_suite_drops_info_metrics_by_default(stubbed_suite):
    snap = rs.run_suite(label="x", quiet=True)
    m = snap["metrics"]

    assert m["retriever.some_metric.avg_score"] == 0.8
    assert m["safety.scope.avg_score"] == 0.9
    assert m["safety.toxicity.avg_score"] == 0.99
    assert m["ops.latency.e2e_p95_ms"] == 1500.0
    assert m["ops.cost.budget_pass"] is True
    # info metrics are trimmed
    assert "safety.scope.pass_rate" not in m
    assert "ops.latency.e2e_p50_ms" not in m
    assert "retriever.some_metric.n" not in m
    assert snap["metadata"]["n_metrics"] == len(m)
    assert snap["metadata"]["label"] == "x"


def test_run_suite_full_keeps_everything(stubbed_suite):
    m = rs.run_suite(quiet=True, full=True)["metrics"]
    assert "safety.scope.pass_rate" in m and "retriever.some_metric.n" in m


def test_main_writes_snapshot(stubbed_suite, tmp_path, monkeypatch, capsys):
    out = tmp_path / "cand.json"
    monkeypatch.setattr("sys.argv", ["run_suite", "--out", str(out), "--quiet", "--label", "t"])
    rs.main()
    snap = json.loads(out.read_text())
    assert snap["metadata"]["label"] == "t"
    assert "SNAPSHOT" in capsys.readouterr().out

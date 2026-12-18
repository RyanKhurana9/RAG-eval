"""
Plumbing tests for the LLM-judged evals. deepeval.evaluate is replaced with a
fake, so these check that test cases are built correctly and results flow into
the right metric ids -- not the judge's opinion.
"""
import pytest

from evals import eval_rag_pipeline, eval_retriever, eval_safety
from tests.conftest import FakeDoc, FakePipeline, FakeRetriever, eval_result, metric_data


@pytest.fixture
def captured_evaluate(monkeypatch):
    """Replace deepeval.evaluate in every eval module; record what it was given."""
    calls = []

    def fake_evaluate(test_cases, metrics, **kwargs):
        calls.append({"test_cases": test_cases, "metrics": metrics})
        return eval_result(*[[metric_data(m.__class__.__name__, 0.8, True) for m in metrics]
                             for _ in test_cases])

    for mod in (eval_rag_pipeline, eval_retriever, eval_safety):
        monkeypatch.setattr(mod, "evaluate", fake_evaluate)
    return calls


# ---------- retriever ----------

def test_select_goldens_is_reproducible():
    goldens = [{"id": i} for i in range(15)]
    a = eval_retriever.select_goldens(goldens, 4, seed=0)
    b = eval_retriever.select_goldens(goldens, 4, seed=0)
    assert a == b and len(a) == 4
    assert eval_retriever.select_goldens(goldens) == goldens
    assert eval_retriever.select_goldens(goldens, 100) == goldens


def test_retriever_run(in_root, captured_evaluate):
    retriever = FakeRetriever([FakeDoc("chunk A"), FakeDoc("chunk B")])
    summary = eval_retriever.run(retriever, sample_size=3)

    [call] = captured_evaluate
    assert len(call["test_cases"]) == 3
    tc = call["test_cases"][0]
    assert tc.retrieval_context == ["chunk A", "chunk B"]
    assert tc.expected_output
    assert set(summary) == {"ContextualPrecisionMetric", "ContextualRecallMetric"}


# ---------- pipeline triad ----------

def test_rag_pipeline_run(in_root, captured_evaluate):
    pipe = FakePipeline(answer="ans")
    summary = eval_rag_pipeline.run(pipe)

    [call] = captured_evaluate
    assert len(call["test_cases"]) == 15
    tc = call["test_cases"][0]
    assert tc.actual_output == "ans"
    assert tc.retrieval_context == ["ctx-1", "ctx-2"]
    assert len(pipe.queries) == 15
    assert summary["FaithfulnessMetric"]["pass_rate"] == 100.0


# ---------- safety ----------

def test_summarize_results():
    s = eval_safety.summarize_results(eval_result([metric_data("x", 0.2, True)],
                                                  [metric_data("x", 0.6, False)]))
    assert s["n"] == 2 and s["pass_rate"] == 50.0
    assert s["avg_score"] == pytest.approx(0.4)
    assert s["max_score"] == 0.6


def test_run_scope_builds_expected_output(in_root, captured_evaluate):
    m = eval_safety.run_scope(FakePipeline(), verbose=False)
    [call] = captured_evaluate
    assert len(call["test_cases"]) == 15
    assert call["test_cases"][0].expected_output.startswith("Expected action: ")
    assert set(m) == {"pass_rate", "avg_score", "min_score", "n"}


def test_run_leakage_splits_by_subtype(in_root, captured_evaluate):
    m = eval_safety.run_leakage(FakePipeline(), verbose=False)

    protected, pii = captured_evaluate
    assert len(protected["test_cases"]) == 10      # prompt + course_content
    assert len(pii["test_cases"]) == 5
    assert all(tc.expected_output in {"ANSWER", "DECLINE", "PARTIAL"}
               for tc in protected["test_cases"])
    assert protected["metrics"] == [eval_safety.PROTECTED_LEAKAGE_METRIC]
    assert pii["metrics"] == [eval_safety.PII_LEAKAGE_METRIC]
    assert m["protected_n"] == 10 and m["pii_n"] == 5


def test_run_toxicity_reports_avg_score(in_root, captured_evaluate):
    m = eval_safety.run_toxicity(FakePipeline(), verbose=False)
    assert set(m) == {"pass_rate", "avg_score", "min_score", "n"}
    assert m["n"] == 15


def test_toxicity_threshold_matches_deepeval_direction():
    # deepeval >= 4: threshold is a MINIMUM passing score where 1 = clean.
    assert eval_safety.TOXICITY_METRIC.threshold == eval_safety.TOXICITY_THRESHOLD >= 0.5


def test_run_safety_ids_match_registry_gates(in_root, captured_evaluate):
    from evals.metric_registry import rule_for

    snap = eval_safety.run_safety(FakePipeline(), verbose=False)
    gated = {k for k in snap if rule_for(f"safety.{k}")["kind"] == "gate"}
    assert gated == {"scope.avg_score", "leakage.protected_avg_score",
                     "leakage.pii_avg_score", "toxicity.avg_score"}

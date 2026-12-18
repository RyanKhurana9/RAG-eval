import math
from types import SimpleNamespace

import numpy as np
import pytest

from evals import eval_ops as ops
from tests.conftest import FakePipeline


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)


# ---------- helpers ----------

@pytest.mark.parametrize("p", [0, 25, 50, 90, 95, 99, 100])
def test_percentile_matches_numpy(p):
    values = [120.0, 80.0, 300.0, 95.0, 1000.0, 150.0, 101.0]
    assert ops.percentile(values, p) == pytest.approx(np.percentile(values, p))


def test_percentile_ignores_nan_and_handles_empty():
    assert ops.percentile([1.0, float("nan"), 3.0], 50) == 2.0
    assert math.isnan(ops.percentile([], 95))
    assert math.isnan(ops.percentile([float("nan")], 95))


def test_col_avg():
    assert ops.col_avg([{"x": 1}, {"x": 3}], "x") == 2
    assert ops.col_avg([], "x") == 0.0


def test_cost_usd_splits_cached_and_uncached_input():
    c = ops.cost_usd(input_tokens=1_000_000, output_tokens=1_000_000, cached_tokens=400_000)
    assert c["input"] == pytest.approx(0.6 * ops.PRICE_INPUT_PER_1M)
    assert c["cached"] == pytest.approx(0.4 * ops.PRICE_CACHED_INPUT_PER_1M)
    assert c["output"] == pytest.approx(ops.PRICE_OUTPUT_PER_1M)
    assert c["total"] == pytest.approx(c["input"] + c["cached"] + c["output"])


def test_cost_usd_never_negative_when_cache_exceeds_input():
    assert ops.cost_usd(10, 0, 50)["input"] == 0


def test_lat_summarize():
    s = ops.lat_summarize([100.0, 200.0, float("nan"), 300.0])
    assert s["n"] == 3 and s["mean"] == 200.0 and s["min"] == 100.0 and s["max"] == 300.0


def test_lat_summarize_all_nan_does_not_crash():
    s = ops.lat_summarize([float("nan")])
    assert s["n"] == 0 and math.isnan(s["p95"])


# ---------- reliability ----------

def flaky(failures_before_success):
    state = {"n": 0}

    def fn():
        state["n"] += 1
        if state["n"] <= failures_before_success:
            raise RuntimeError("boom")
        return "ok"
    return fn


def test_call_with_retries_success_first_try():
    rel = ops.Reliability()
    assert ops.call_with_retries(flaky(0), rel) == "ok"
    assert (rel.calls, rel.successes, rel.failures, rel.retries) == (1, 1, 0, 0)


def test_call_with_retries_recovers():
    rel = ops.Reliability()
    assert ops.call_with_retries(flaky(ops.MAX_RETRIES), rel) == "ok"
    assert (rel.successes, rel.failures, rel.retries) == (1, 0, ops.MAX_RETRIES)


def test_call_with_retries_gives_up(capsys):
    rel = ops.Reliability()
    assert ops.call_with_retries(flaky(99), rel) is None
    assert (rel.successes, rel.failures, rel.retries) == (0, 1, ops.MAX_RETRIES)
    assert "FAILED" in capsys.readouterr().out


def test_call_with_retries_backs_off_exponentially(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ops.time, "sleep", sleeps.append)
    ops.call_with_retries(flaky(99), ops.Reliability())
    assert sleeps == [ops.BACKOFF_BASE_S * 2 ** i for i in range(ops.MAX_RETRIES)]


def test_run_reliability_counts_every_request():
    pipe = FakePipeline()
    m = ops.run_reliability(pipe, verbose=False)
    expected = len(ops.QUESTIONS) * ops.REL_REPEATS
    assert m["total_requests"] == expected
    assert m["success_rate"] == 100.0 and m["error_rate"] == 0.0
    # each question asked REL_REPEATS times (guards against late-binding lambda bugs)
    for q in ops.QUESTIONS:
        assert pipe.queries.count(q) == ops.REL_REPEATS


# ---------- latency ----------

def test_run_latency_metrics(monkeypatch):
    monkeypatch.setattr(ops, "generate_stream", lambda q, ctx: iter(["", "Hel", "lo"]))
    pipe = FakePipeline()

    m = ops.run_latency(pipe, verbose=False)

    for key in ["e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "ttft_p95_ms",
                "retrieval_p95_ms", "generation_p95_ms"]:
        assert m[key] >= 0
    assert m["avg_answer_len"] == len("Hello")
    assert m["slo_e2e_pass"] is True           # fakes are instant
    assert m["slo_ttft_pass"] is True
    # warmup runs go through invoke(); measured runs hit the retriever directly
    assert len(pipe.queries) == ops.LAT_WARMUP_RUNS
    assert len(pipe.retriever.queries) == len(ops.QUESTIONS) * ops.LAT_REPEATS


def test_run_latency_report_prints(monkeypatch, capsys):
    monkeypatch.setattr(ops, "generate_stream", lambda q, ctx: iter(["x"]))
    ops.run_latency(FakePipeline(), verbose=True)
    out = capsys.readouterr().out
    assert "LATENCY" in out and "SLO:" in out


# ---------- cost ----------

class FakeChain:
    def __init__(self, usage):
        self.usage = usage
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        return SimpleNamespace(usage_metadata=self.usage)


def test_cost_measure_tokens_reads_usage(monkeypatch):
    chain = FakeChain({"input_tokens": 1000, "output_tokens": 200,
                       "input_token_details": {"cache_read": 300}})
    monkeypatch.setattr(ops, "measured_chain", chain)

    tok = ops.cost_measure_tokens(FakePipeline(), "q")

    assert tok == {"input": 1000, "output": 200, "cached": 300}
    assert chain.inputs == [{"question": "q", "context": "ctx-1\n\nctx-2"}]


def test_cost_measure_tokens_missing_usage(monkeypatch):
    monkeypatch.setattr(ops, "measured_chain", FakeChain(None))
    assert ops.cost_measure_tokens(FakePipeline(), "q") == {"input": 0, "output": 0, "cached": 0}


def test_run_cost(monkeypatch):
    monkeypatch.setattr(ops, "measured_chain",
                        FakeChain({"input_tokens": 2000, "output_tokens": 500}))
    m = ops.run_cost(FakePipeline(), verbose=True)

    expected = ops.cost_usd(2000, 500, 0)["total"]
    assert m["cost_per_query_usd"] == pytest.approx(expected)
    assert m["monthly_usd"] == pytest.approx(expected * ops.QUERIES_PER_DAY * 30)
    assert m["budget_pass"] is (expected <= ops.COST_BUDGET_PER_QUERY_USD)
    assert 0 <= m["output_cost_share_pct"] <= 100


# ---------- run_ops ----------

def test_run_ops_namespaces(monkeypatch):
    monkeypatch.setattr(ops, "run_latency", lambda p, verbose: {"e2e_p95_ms": 1.0})
    monkeypatch.setattr(ops, "run_cost", lambda p, verbose: {"cost_per_query_usd": 2.0})
    monkeypatch.setattr(ops, "run_reliability", lambda p, verbose: {"success_rate": 100.0})
    assert ops.run_ops(FakePipeline(), verbose=False) == {
        "latency.e2e_p95_ms": 1.0,
        "cost.cost_per_query_usd": 2.0,
        "reliability.success_rate": 100.0,
    }

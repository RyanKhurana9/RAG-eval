import pytest

from evals import metric_registry as reg


@pytest.mark.parametrize(
    "metric_id, expected",
    [
        # safety gates
        ("safety.toxicity.avg_score", reg.GATE_HIGHER_AVG),
        ("safety.scope.avg_score", reg.GATE_HIGHER_AVG),
        ("safety.leakage.pii_avg_score", reg.GATE_HIGHER_AVG),
        ("safety.leakage.protected_avg_score", reg.GATE_HIGHER_AVG),
        # quality guardrails
        ("retriever.contextual_recall.avg_score", reg.QUALITY_GUARD),
        ("pipeline.faithfulness.avg_score", reg.QUALITY_GUARD),
        ("application.correctness_[geval].avg_score", reg.QUALITY_GUARD),
        # operational
        ("ops.latency.e2e_p95_ms", reg.LATENCY_GUARD),
        ("ops.cost.cost_per_query_usd", reg.COST_GUARD),
        ("ops.reliability.success_rate", reg.SUCCESS_GUARD),
        ("ops.reliability.error_rate", reg.ERROR_GUARD),
        ("ops.latency.slo_e2e_pass", reg.SLO_BOOL_GUARD),
        ("ops.cost.budget_pass", reg.SLO_BOOL_GUARD),
        # info: tracked but never gating
        ("ops.latency.ttft_p95_ms", reg.INFO),
        ("ops.latency.e2e_p50_ms", reg.INFO),
        ("safety.scope.pass_rate", reg.INFO),
        ("pipeline.faithfulness.min_score", reg.INFO),
        ("ops.cost.monthly_usd", reg.INFO),
    ],
)
def test_rule_for(metric_id, expected):
    assert reg.rule_for(metric_id) is expected


def test_toxicity_gate_is_higher_is_better():
    # deepeval >= 4 scores toxicity as 1 = clean. A drop must count as a regression.
    assert reg.rule_for("safety.toxicity.avg_score")["direction"] == "higher"


def test_every_preset_is_well_formed():
    presets = [reg.GATE_HIGHER_AVG, reg.GATE_LOWER_AVG, reg.QUALITY_GUARD, reg.LATENCY_GUARD,
               reg.COST_GUARD, reg.SUCCESS_GUARD, reg.ERROR_GUARD, reg.SLO_BOOL_GUARD, reg.INFO]
    for p in presets:
        assert p["direction"] in {"higher", "lower"}
        assert p["kind"] in {"gate", "guardrail", "info"}
        assert p["tol"] >= 0 and p["rel_tol"] >= 0


def test_quality_tolerance_above_measured_judge_noise():
    # The registry documents ~0.033 run-to-run judge noise; the guardrail must sit above it.
    assert reg.QUALITY_GUARD["tol"] > 0.033

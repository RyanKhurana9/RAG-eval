"""
Component-level evaluation of the RETRIEVER, in isolation.

    contextual precision -- are the relevant chunks ranked at the top?
    contextual recall    -- does the retrieved context cover the ideal answer?

    python -m evals.eval_retriever
"""
import random

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.models import OllamaModel

from evals.harness import load_goldens, summarize_by_metric, print_summary

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7

judge_model = OllamaModel(model="llama3.1:8b")


def select_goldens(goldens, sample_size=None, seed=0):
    """Return all goldens, or a reproducible random sample of them.

    A fixed seed keeps the sample identical between baseline and candidate runs,
    so a regression diff is not polluted by different questions being drawn.
    """
    if sample_size is None or sample_size >= len(goldens):
        return list(goldens)
    return random.Random(seed).sample(goldens, sample_size)


def build_test_cases(retriever, goldens):
    test_cases = []
    for g in goldens:
        retrieved = retriever.invoke(g["query"])
        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                actual_output="(generator not evaluated in this run)",
                retrieval_context=[doc.page_content for doc in retrieved],
            )
        )
    return test_cases


def run(retriever, sample_size=None, seed=0):
    goldens = select_goldens(load_goldens(GOLDEN_PATH), sample_size, seed)
    test_cases = build_test_cases(retriever, goldens)

    metrics = [
        ContextualPrecisionMetric(threshold=THRESHOLD, model=judge_model, include_reason=True),
        ContextualRecallMetric(threshold=THRESHOLD, model=judge_model, include_reason=True),
    ]

    result = evaluate(test_cases=test_cases, metrics=metrics)
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the reranking retriever, then run."""
    from src.reranker import RerankingRetriever
    return run(RerankingRetriever())


if __name__ == "__main__":
    print_summary("retriever", run_local())

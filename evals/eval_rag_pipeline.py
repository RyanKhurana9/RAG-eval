"""
Pipeline-level evaluation: the RAG triad on LIVE pipeline output.

    contextual relevancy -- is the retrieved context relevant to the query?
    faithfulness         -- is the answer supported by the retrieved context?
    answer relevancy     -- does the answer address the query?

    python -m evals.eval_rag_pipeline
"""
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import OllamaModel

from evals.harness import load_goldens, summarize_by_metric, print_summary

llm_as_judge = OllamaModel(model="llama3.1:8b")
GOLDENS_PATH = "goldens/faithfulness_dataset.json"
THRESHOLD = 0.7


def build_test_cases(rag, goldens):
    """Run the pipeline on each golden query and wrap the output as a test case."""
    test_cases = []
    for golden in goldens:
        result = rag.invoke(golden["query"])
        test_cases.append(
            LLMTestCase(
                input=golden["query"],
                actual_output=result["answer"],          # what the generator produced
                retrieval_context=result["context"],     # what the retriever returned
            )
        )
    return test_cases


def run(rag):
    # 1. LOAD queries (context comes from the pipeline, not the goldens)
    goldens = load_goldens(GOLDENS_PATH)
    test_cases = build_test_cases(rag, goldens)

    # 2. THE TRIAD
    metrics = [
        AnswerRelevancyMetric(model=llm_as_judge, threshold=THRESHOLD, include_reason=True),
        FaithfulnessMetric(model=llm_as_judge, threshold=THRESHOLD, include_reason=True),
        ContextualRelevancyMetric(model=llm_as_judge, threshold=THRESHOLD, include_reason=True),
    ]

    # 3. EVALUATE
    result = evaluate(test_cases=test_cases, metrics=metrics)
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    from src.rag_pipeline import RagPipeline
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())

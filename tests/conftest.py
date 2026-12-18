"""
Shared test setup.

These are fast, offline unit tests: no Ollama, no Groq, no Chroma store, no
cross-encoder download. Every external dependency is replaced with a fake. The
real LLM-judged evals are run separately (python -m evals.run_suite).
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# src/generator.py builds a ChatGroq client at import time, which refuses to
# construct without a key. A dummy is enough: no test makes a network call.
os.environ.setdefault("GROQ_API_KEY", "test-dummy-key")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeDoc:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


class FakeStore:
    """Mimics Chroma.similarity_search: returns the first k docs, records calls."""

    def __init__(self, docs):
        self.docs = docs
        self.calls = []

    def similarity_search(self, query, k):
        self.calls.append((query, k))
        return self.docs[:k]


class FakeReranker:
    """Mimics CrossEncoder.predict: scores each (query, text) pair from a lookup."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)
        return [self.scores[text] for _, text in pairs]


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return self.docs


class FakePipeline:
    """Stands in for RagPipeline in the operational/safety evals."""

    def __init__(self, docs=None, answer="an answer"):
        self.retriever = FakeRetriever(docs or [FakeDoc("ctx-1"), FakeDoc("ctx-2")])
        self.answer = answer
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return {"query": query, "context": [d.page_content for d in self.retriever.docs],
                "answer": self.answer}


def metric_data(name, score, success):
    return SimpleNamespace(name=name, score=score, success=success)


def eval_result(*per_test_metrics):
    """Build a fake DeepEval EvaluationResult: one test result per argument."""
    return SimpleNamespace(
        test_results=[SimpleNamespace(metrics_data=list(ms)) for ms in per_test_metrics]
    )


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def in_root(monkeypatch):
    """Run from the project root so relative golden paths resolve."""
    monkeypatch.chdir(ROOT)
    return ROOT

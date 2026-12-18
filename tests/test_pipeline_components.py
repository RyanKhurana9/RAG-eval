"""Unit tests for src/: retriever loading, reranker ordering, pipeline wiring."""
from src.rag_pipeline import RAGPipline, RagPipeline
from src.reranker import RerankingRetriever
from src.retriever import load_transcripts
from tests.conftest import FakeDoc, FakeReranker, FakeRetriever, FakeStore


# ---------- retriever.load_transcripts ----------

VTT = """WEBVTT

00:00:01.000 --> 00:00:03.000
Hello and welcome.

00:00:03.500 --> 00:00:05.000
Today we cover evals.
"""


def test_load_transcripts_strips_vtt_and_tags_session(tmp_path):
    (tmp_path / "Course Session 2.vtt").write_text(VTT)
    (tmp_path / "Course Session 10.vtt").write_text(VTT)
    (tmp_path / "notes.txt").write_text("ignored")

    docs = load_transcripts(str(tmp_path))

    assert sorted(d.metadata["SessionID"] for d in docs) == ["10", "2"]
    for d in docs:
        assert d.page_content == "Hello and welcome. Today we cover evals."
        assert "-->" not in d.page_content and "WEBVTT" not in d.page_content


def test_load_transcripts_tolerates_unnumbered_file(tmp_path):
    (tmp_path / "intro.vtt").write_text(VTT)
    [doc] = load_transcripts(str(tmp_path))
    assert doc.metadata["SessionID"] == "unknown"


def test_load_transcripts_real_data(in_root):
    docs = load_transcripts("data")
    assert len(docs) == 8
    assert sorted(int(d.metadata["SessionID"]) for d in docs) == list(range(1, 9))


# ---------- reranker ----------

def test_reranker_reorders_by_cross_encoder_score():
    docs = [FakeDoc("a"), FakeDoc("b"), FakeDoc("c"), FakeDoc("d")]
    store = FakeStore(docs)
    reranker = FakeReranker({"a": 0.1, "b": 0.9, "c": 0.5, "d": 0.7})

    r = RerankingRetriever(fetch_k=4, top_k=2, store=store, reranker=reranker)
    out = r.invoke("q")

    assert [d.page_content for d in out] == ["b", "d"]
    assert store.calls == [("q", 4)]               # one vector search, not two
    assert reranker.calls == [[("q", "a"), ("q", "b"), ("q", "c"), ("q", "d")]]


def test_reranker_top_k_larger_than_candidates():
    store = FakeStore([FakeDoc("a")])
    r = RerankingRetriever(fetch_k=10, top_k=5, store=store, reranker=FakeReranker({"a": 1.0}))
    assert [d.page_content for d in r.invoke("q")] == ["a"]


def test_reranker_no_candidates_skips_model():
    reranker = FakeReranker({})
    r = RerankingRetriever(store=FakeStore([]), reranker=reranker)
    assert r.invoke("q") == []
    assert reranker.calls == []


# ---------- pipeline ----------

def test_pipeline_returns_triad_and_passes_context_to_generator():
    retriever = FakeRetriever([FakeDoc("chunk 1"), FakeDoc("chunk 2")])
    seen = {}

    def fake_generate(query, context):
        seen["args"] = (query, context)
        return "grounded answer"

    rag = RagPipeline(retriever=retriever, generate_fn=fake_generate)
    out = rag.invoke("what is drift?")

    assert out == {"query": "what is drift?", "context": ["chunk 1", "chunk 2"],
                   "answer": "grounded answer"}
    assert seen["args"] == ("what is drift?", ["chunk 1", "chunk 2"])
    assert rag.retriever is retriever          # evals reach the retriever via .retriever


def test_legacy_class_name_still_works():
    assert RAGPipline is RagPipeline

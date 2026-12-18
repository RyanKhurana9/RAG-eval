from functools import lru_cache

from langsmith import traceable

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_cross_encoder():
    """Load the cross-encoder once, on first use (not at import time)."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL)


class RerankingRetriever:
    def __init__(self, fetch_k=10, top_k=5, store=None, reranker=None):
        if store is None:
            from .retriever import load_store
            store = load_store()
        self.store = store                      # chroma vector store
        self.fetch_k = fetch_k                  # how many the bi-encoder brings back (over-retrieve)
        self.top_k = top_k                      # how many to keep after reranking
        self.reranker = reranker or get_cross_encoder()

    @traceable(run_type="retriever", name="RerankingRetriever")
    def invoke(self, query):
        # step-1 fetch fetch_k candidates using the bi-encoder (vector search)
        candidates = self.store.similarity_search(query, k=self.fetch_k)
        if not candidates:
            return []

        # step-2 the cross-encoder scores raw (query, document) pairs
        rerank_input = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(rerank_input)

        # step-3 sort by score and keep the top_k
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[: self.top_k]]

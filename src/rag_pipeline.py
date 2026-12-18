from src.generator import generate


class RagPipeline:
    """retrieve -> rerank -> generate.

    `retriever` and `generate_fn` are injectable so the pipeline can be unit
    tested (and so the eval suite can share one retriever across evals).
    """

    def __init__(self, fetch_k=10, top_k=5, retriever=None, generate_fn=None):
        if retriever is None:
            from src.reranker import RerankingRetriever
            retriever = RerankingRetriever(fetch_k=fetch_k, top_k=top_k)
        self.retriever = retriever
        self.generate_fn = generate_fn or generate

    def invoke(self, query):
        # step1 get the top k retrieved documents using the reranking retriever
        retrieved_docs = self.retriever.invoke(query)

        # send these retrieved doc to the generator to produce an answer
        context = [doc.page_content for doc in retrieved_docs]

        answer = self.generate_fn(query, context)

        # return all three legs of the triad so the eval harness can score them
        return {
            "query": query,
            "context": context,
            "answer": answer,
        }


# Backwards-compatible alias for the original (misspelled) class name.
RAGPipline = RagPipeline


if __name__ == "__main__":
    rag_pipeline = RagPipeline(fetch_k=10, top_k=5)
    query = "what is online eval?"
    print("........ Pipeline started ........")
    result = rag_pipeline.invoke(query)
    print("Query:", result["query"])
    print("*" * 60)
    print("Context:", result["context"])
    print("*" * 60)
    print("Answer:", result["answer"])
    print("*" * 60)

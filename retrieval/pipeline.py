#Responsibility: Coordinate the retrieval process.

from retrieval.vector_retriever import VectorRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker


class RetrievalPipeline:

    def __init__(
        self,
        faiss_store,
        bm25_store,
    ):
        self.vector = VectorRetriever(faiss_store)
        self.bm25 = BM25Retriever(bm25_store)
        self.hybrid = HybridRetriever()
        self.reranker = CrossEncoderReranker()

    def retrieve(
        self,
        query,
        top_k=5,
    ):

        vector_results = self.vector.retrieve(
            query,
            top_k=10,
        )

        bm25_results = self.bm25.retrieve(
            query,
            top_k=10,
        )

        merged = self.hybrid.merge(
            vector_results,
            bm25_results,
        )

        return self.reranker.rerank(
            query,
            merged,
            top_k=top_k,
        )

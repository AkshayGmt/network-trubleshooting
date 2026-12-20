#Responsibility: Merge dense and sparse retrieval results.
from retrieval.models import HybridResult


class HybridRetriever:

    def __init__(
        self,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
    ):
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def merge(
        self,
        vector_results,
        bm25_results,
    ):

        merged = {}

        for result in vector_results:

            merged[result.chunk.chunk_id] = HybridResult(
                chunk=result.chunk,
                vector_score=result.score,
                bm25_score=0.0,
                final_score=0.0,
            )

        for result in bm25_results:

            if result.chunk.chunk_id not in merged:

                merged[result.chunk.chunk_id] = HybridResult(
                    chunk=result.chunk,
                    vector_score=0.0,
                    bm25_score=result.score,
                    final_score=0.0,
                )

            else:

                merged[result.chunk.chunk_id].bm25_score = result.score

        for item in merged.values():

            item.final_score = (
                self.vector_weight * item.vector_score
                + self.bm25_weight * item.bm25_score
            )

        return sorted(
            merged.values(),
            key=lambda x: x.final_score,
            reverse=True,
        )

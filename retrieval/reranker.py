#Responsibility: Re-rank hybrid results with a CrossEncoder.
#cross-encoder/ms-marco-MiniLM-L-6-v2

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query,
        results,
        top_k=5,
    ):

        pairs = [
            (query, r.chunk.text)
            for r in results
        ]

        scores = self.model.predict(pairs)

        for result, score in zip(results, scores):

            result.final_score = float(score)

        return sorted(
            results,
            key=lambda x: x.final_score,
            reverse=True,
        )[:top_k]

import pickle

from rank_bm25 import BM25Okapi

from .models import IndexedChunk, SearchResult


class BM25Store:

    def __init__(self):

        self.index = None
        self.chunks = []

    def build(
        self,
        chunks: list[IndexedChunk],
    ):

        corpus = [
            chunk.text.split()
            for chunk in chunks
        ]

        self.index = BM25Okapi(corpus)

        self.chunks = chunks

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:

        scores = self.index.get_scores(
            query.split()
        )

        ranked = sorted(
            zip(scores, self.chunks),
            reverse=True,
            key=lambda x: x[0],
        )[:top_k]

        return [
            SearchResult(
                chunk=chunk,
                score=float(score),
            )
            for score, chunk in ranked
        ]

    def save(
        self,
        path: str,
    ):

        with open(path, "wb") as f:
            pickle.dump(
                self,
                f,
            )

    @staticmethod
    def load(
        path: str,
    ):

        with open(path, "rb") as f:
            return pickle.load(f)

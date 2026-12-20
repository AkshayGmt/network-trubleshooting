#Responsibility: Retrieve top-k chunks using BM25.
from indexing.bm25_store import BM25Store


class BM25Retriever:

    def __init__(self, bm25_store: BM25Store):
        self.bm25 = bm25_store

    def retrieve(self, query: str, top_k: int = 10):

        return self.bm25.search(
            query,
            top_k=top_k
        )
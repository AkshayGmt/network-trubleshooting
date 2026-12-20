import pickle

import faiss
import numpy as np

from .models import EmbeddedChunk, SearchResult

from .models import IndexedChunk
class FAISSStore:

    def __init__(self):

        self.index = None
        self.chunks = []

    def build(
        self,
        chunks: list[IndexedChunk],
    ):

        vectors = np.array(
            [c.embedding for c in chunks],
            dtype=np.float32,
        )

        dimension = vectors.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(vectors)

        self.chunks = chunks

    def search(
        self,
        embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:

        vector = np.array(
            [embedding],
            dtype=np.float32,
        )

        scores, indices = self.index.search(vector, top_k)

        results = []

        for score, idx in zip(scores[0], indices[0]):

            results.append(
                SearchResult(
                    chunk=self.chunks[idx],
                    score=float(score),
                )
            )

        return results

    def save(
        self,
        index_path: str,
        metadata_path: str,
    ):

        faiss.write_index(
            self.index,
            index_path,
        )

        with open(metadata_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def load(
        self,
        index_path: str,
        metadata_path: str,
    ):

        self.index = faiss.read_index(index_path)

        with open(metadata_path, "rb") as f:
            self.chunks = pickle.load(f)
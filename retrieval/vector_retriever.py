#Responsibility: Retrieve top-k chunks from FAISS.
from indexing.faiss_store import FAISSStore
from indexing.embedding_generator import EmbeddingGenerator


class VectorRetriever:

    def __init__(self, faiss_store: FAISSStore):
        self.faiss = faiss_store
        self.embedder = EmbeddingGenerator()

    def retrieve(self, query: str, top_k: int = 10):

        embedding = self.embedder.model.encode(
            query,
            normalize_embeddings=True
        )

        return self.faiss.search(
            embedding.tolist(),
            top_k=top_k
        )

from indexing.embedding_generator import EmbeddingGenerator
from indexing.faiss_store import FAISSStore
from indexing.bm25_store import BM25Store
from indexing.models import IndexedChunk


class IndexingPipeline:

    def __init__(self):

        self.embedder = EmbeddingGenerator()

        self.faiss = FAISSStore()

        self.bm25 = BM25Store()

    def build_indexes(
        self,
        chunks: list[IndexedChunk],
    ):

        embedded_chunks = self.embedder.generate(chunks)

        self.faiss.build(embedded_chunks)

        self.bm25.build(chunks)

        return {
            "embedded_chunks": len(embedded_chunks),
            "faiss_vectors": len(embedded_chunks),
            "bm25_documents": len(chunks),
        }
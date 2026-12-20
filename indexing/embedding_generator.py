from sentence_transformers import SentenceTransformer

from .models import IndexedChunk


class EmbeddingGenerator:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)

    def generate(
        self,
        chunks: list[IndexedChunk],
    ) -> list[IndexedChunk]:

        texts = [chunk.text for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
        )

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding.tolist()
        print(type(chunks[0]))
        print(chunks[0])
        return chunks
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(slots=True)
class IndexedChunk:
    """
    Standard chunk model used throughout the entire RAG pipeline.

    ingestion
        ↓
    indexing
        ↓
    retrieval
        ↓
    llm
    """

    chunk_id: int

    text: str

    metadata: Any

    embedding: Optional[list[float]] = field(
        default=None
    )


@dataclass(slots=True)
class EmbeddedChunk:
    """
    Chunk with embedding.
    """

    chunk: IndexedChunk

    embedding: list[float]


@dataclass(slots=True)
class SearchResult:
    """
    Retrieval result.
    """

    chunk: IndexedChunk

    score: float
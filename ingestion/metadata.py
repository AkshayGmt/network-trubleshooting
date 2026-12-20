#Responsibility: Generate metadata for each chunk.
#Only creates metadata.

from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk


@dataclass(slots=True)
class ChunkMetadata:
    document_name: str
    chunk_id: int
    word_count: int
    character_count: int


class MetadataExtractor:

    def build(
        self,
        document_path: str,
        chunk: Chunk,
    ) -> ChunkMetadata:

        return ChunkMetadata(
            document_name=Path(document_path).name,
            chunk_id=chunk.chunk_id,
            word_count=len(chunk.text.split()),
            character_count=len(chunk.text),
        )

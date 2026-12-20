#This orchestrates the ingestion process.
#Coordinates the entire ingestion workflow.
from .chunker import RecursiveChunker
from .metadata import MetadataExtractor
from .semantic_refiner import SemanticRefiner
from indexing.models import IndexedChunk

class IngestionPipeline:

    def __init__(self):

        self.chunker = RecursiveChunker()

        self.refiner = SemanticRefiner()

        self.metadata = MetadataExtractor()

    def run(
        self,
        document_path: str,
        text: str,
    ):

        chunks = self.chunker.split(text)

        chunks = self.refiner.refine(chunks)

        results = []

        for chunk in chunks:

            metadata = self.metadata.build(
                document_path,
                chunk
            )

            results.append(
    IndexedChunk(
        chunk_id=chunk.chunk_id,
        text=chunk.text,
        metadata=metadata,
    )
)
            print(type(results[0]), results[0])

        return results


#Responsibility: Split extracted text into overlapping chunks
#Only splits text.

from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(slots=True)
class Chunk:
    chunk_id: int
    text: str


class RecursiveChunker:
    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                " ",
                ""
            ]
        )

    def split(self, text: str) -> List[Chunk]:
        chunks = self.splitter.split_text(text)

        return [
            Chunk(
                chunk_id=i + 1,
                text=chunk.strip()
            )
            for i, chunk in enumerate(chunks)
            if chunk.strip()
        ]

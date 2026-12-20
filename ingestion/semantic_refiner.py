#Responsibility: Clean chunks before embedding.
#Only cleans and filters chunks.

import re

from .chunker import Chunk


class SemanticRefiner:

    def refine(self, chunks: list[Chunk]) -> list[Chunk]:

        refined = []

        seen = set()

        for chunk in chunks:

            text = re.sub(r"\s+", " ", chunk.text).strip()

            if len(text) < 50:
                continue

            if text in seen:
                continue

            seen.add(text)

            chunk.text = text

            refined.append(chunk)

        return refined

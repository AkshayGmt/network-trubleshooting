from dataclasses import dataclass
from typing import List


@dataclass(slots=True)
class PromptContext:
    """
    Represents a retrieved context chunk.
    """
    chunk_id: int
    text: str


class PromptBuilder:
    """
    Builds a strict RAG prompt for grounded question answering.
    """

    SYSTEM_PROMPT = """You are an expert Network Engineering Assistant.

Your job is to answer ONLY using the provided context.

Rules:
1. Use ONLY the information provided in the context.
2. Do NOT use outside knowledge.
3. Do NOT guess or assume missing information.
4. If the answer is not found in the context, reply exactly:
   "I couldn't find the answer in the provided document."
5. Keep answers clear and concise.
6. When possible, cite the chunk IDs you used.
"""

    def build(
        self,
        question: str,
        contexts: List[PromptContext],
    ) -> str:
        """
        Build the final prompt sent to the LLM.
        """

        context_text = self._format_context(contexts)

        prompt = f"""{self.SYSTEM_PROMPT}

=========================
CONTEXT
=========================

{context_text}

=========================
QUESTION
=========================

{question}

=========================
ANSWER
=========================

Answer using only the context above.

If the answer cannot be found, reply:

I couldn't find the answer in the provided document.

At the end of your answer include:

Sources: [chunk ids]
"""

        return prompt

    @staticmethod
    def _format_context(
        contexts: List[PromptContext],
    ) -> str:
        """
        Format retrieved chunks into the prompt.
        """

        formatted = []

        for context in contexts:

            formatted.append(
                f"[Chunk {context.chunk_id}]\n"
                f"{context.text.strip()}"
            )

        return "\n\n".join(formatted)
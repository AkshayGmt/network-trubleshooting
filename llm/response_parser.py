from dataclasses import dataclass
from typing import List

from retrieval.models import HybridResult
from .llm_service import LLMResponse


@dataclass(slots=True)
class Citation:
    chunk_id: int
    score: float


@dataclass(slots=True)
class ParsedResponse:
    answer: str
    citations: List[Citation]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ResponseParser:
    """
    Converts the raw LLM response into the application's
    standard response format.
    """

    def parse(
        self,
        llm_response: LLMResponse,
        retrieved_chunks: List[HybridResult],
    ) -> ParsedResponse:

        citations = []

        for chunk in retrieved_chunks:

            citations.append(
                Citation(
                    chunk_id=chunk.chunk.chunk_id,
                    score=chunk.final_score,
                )
            )

        return ParsedResponse(
            answer=llm_response.answer,
            citations=citations,
            model=llm_response.model,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
        )
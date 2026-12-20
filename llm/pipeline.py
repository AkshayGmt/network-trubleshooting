from llm.prompt_builder import (
    PromptBuilder,
    PromptContext,
)
from llm.llm_service import LLMService
from llm.response_parser import ResponseParser

from retrieval.pipeline import RetrievalPipeline


class LLMPipeline:
    """
    End-to-end RAG pipeline.

    Query
        ↓
    Retrieval
        ↓
    Prompt Builder
        ↓
    LLM
        ↓
    Response Parser
    """

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
    ):

        self.retrieval = retrieval_pipeline

        self.prompt_builder = PromptBuilder()

        self.llm = LLMService()

        self.parser = ResponseParser()

    def generate(
        self,
        question: str,
        top_k: int = 5,
    ):

        retrieved_chunks = self.retrieval.retrieve(
            query=question,
            top_k=top_k,
        )

        contexts = [
            PromptContext(
                chunk_id=result.chunk.chunk_id,
                text=result.chunk.text,
            )
            for result in retrieved_chunks
        ]

        prompt = self.prompt_builder.build(
            question=question,
            contexts=contexts,
        )

        llm_response = self.llm.generate(prompt)

        response = self.parser.parse(
            llm_response=llm_response,
            retrieved_chunks=retrieved_chunks,
        )

        return response
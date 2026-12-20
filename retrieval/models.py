from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class RetrievalResult:
    chunk: Any
    score: float
    source: str


@dataclass(slots=True)
class HybridResult:
    chunk: Any
    vector_score: float
    bm25_score: float
    final_score: float
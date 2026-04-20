from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SourceDocument:
    source_id: str
    path: str
    content: str
    source_type: str  # code | docs


@dataclass(slots=True)
class KnowledgeRecord:
    record_id: str
    content: str
    embedding: list[float]
    metadata: dict[str, Any]


@dataclass(slots=True)
class RetrievalResult:
    record_id: str
    score: float
    content: str
    metadata: dict[str, Any]

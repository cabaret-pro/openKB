from typing import Protocol

from openkb.domain.models import KnowledgeRecord, RetrievalResult


class KnowledgeBase(Protocol):
    def upsert_many(self, records: list[KnowledgeRecord]) -> int:
        ...

    def query(
        self,
        vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievalResult]:
        ...

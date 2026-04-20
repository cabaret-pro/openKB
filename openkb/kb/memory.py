from __future__ import annotations

from math import sqrt

from openkb.domain.models import KnowledgeRecord, RetrievalResult


class InMemoryKnowledgeBase:
    def __init__(self) -> None:
        self._records: dict[str, KnowledgeRecord] = {}

    def upsert_many(self, records: list[KnowledgeRecord]) -> int:
        for record in records:
            self._records[record.record_id] = record
        return len(records)

    def query(
        self,
        vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievalResult]:
        scored: list[tuple[float, KnowledgeRecord]] = []
        for record in self._records.values():
            if filters and not all(record.metadata.get(k) == v for k, v in filters.items()):
                continue
            score = _cosine_similarity(vector, record.embedding)
            scored.append((score, record))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievalResult(
                record_id=record.record_id,
                score=score,
                content=record.content,
                metadata=record.metadata,
            )
            for score, record in scored[:top_k]
        ]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    size = min(len(a), len(b))
    if size == 0:
        return 0.0
    left = a[:size]
    right = b[:size]
    numerator = sum(x * y for x, y in zip(left, right))
    denom_left = sqrt(sum(x * x for x in left))
    denom_right = sqrt(sum(y * y for y in right))
    if denom_left == 0 or denom_right == 0:
        return 0.0
    return numerator / (denom_left * denom_right)

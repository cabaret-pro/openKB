from openkb.domain.models import KnowledgeRecord
from openkb.kb.memory import InMemoryKnowledgeBase


def test_memory_kb_applies_filters_and_similarity():
    kb = InMemoryKnowledgeBase()
    kb.upsert_many(
        [
            KnowledgeRecord(
                record_id="a",
                content="python function docs",
                embedding=[1.0, 0.0],
                metadata={"source_type": "code", "path": "src/app.py"},
            ),
            KnowledgeRecord(
                record_id="b",
                content="business process manual",
                embedding=[0.0, 1.0],
                metadata={"source_type": "docs", "path": "docs/process.md"},
            ),
        ]
    )

    results = kb.query(vector=[0.9, 0.1], top_k=2, filters={"source_type": "code"})

    assert len(results) == 1
    assert results[0].record_id == "a"

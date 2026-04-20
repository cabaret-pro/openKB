from openkb.domain.models import SourceDocument
from openkb.pipeline import KnowledgeIngestionPipeline


class FakeEmbedder:
    def embed(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class FakeKnowledgeBase:
    def __init__(self) -> None:
        self.records = []

    def upsert_many(self, records) -> int:
        self.records.extend(records)
        return len(records)

    def query(self, vector, top_k, filters=None):
        return []


def test_pipeline_ingests_code_and_docs():
    docs = [
        SourceDocument(
            source_id="src-main",
            path="src/main.py",
            content="def hello():\n    return 'world'",
            source_type="code",
        ),
        SourceDocument(
            source_id="readme",
            path="README.md",
            content="This service handles customer billing and reconciliation.",
            source_type="docs",
        ),
    ]

    kb = FakeKnowledgeBase()
    pipeline = KnowledgeIngestionPipeline(embedder=FakeEmbedder(), knowledge_base=kb)

    inserted = pipeline.ingest_documents(docs)

    assert inserted == len(kb.records)
    assert inserted >= 2
    assert all(record.embedding for record in kb.records)
    assert {record.metadata["source_type"] for record in kb.records} == {"code", "docs"}

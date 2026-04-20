from openkb.domain.models import RetrievalResult
from openkb.mcp_server import KnowledgeQueryService


class FakeEmbedder:
    def embed(self, text: str) -> list[float]:
        return [0.5, 1.5]


class FakeKnowledgeBase:
    def query(self, vector, top_k, filters=None):
        return [
            RetrievalResult(
                record_id="chunk-1",
                score=0.96,
                content="def calculate_tax(total): ...",
                metadata={"path": "src/tax.py", "source_type": "code"},
            )
        ]


class FakeGenerator:
    model_id = "fake-model"

    def generate(self, query: str, intent: str, retrieved_context):
        return f"Generated answer for {intent}: {query} ({len(retrieved_context)} chunks)"


def test_query_service_applies_intent_filter():
    service = KnowledgeQueryService(embedder=FakeEmbedder(), knowledge_base=FakeKnowledgeBase())
    payload = service.query("how tax is calculated", intent="code_completion", top_k=3)

    assert payload["intent"] == "code_completion"
    assert len(payload["results"]) == 1
    assert payload["results"][0]["path"] == "src/tax.py"
    assert payload["generation"]["enabled"] is False
    assert payload["generation"]["answer"] is None


def test_query_service_optionally_generates_grounded_answer():
    service = KnowledgeQueryService(
        embedder=FakeEmbedder(),
        knowledge_base=FakeKnowledgeBase(),
        generator=FakeGenerator(),
        default_generate=False,
    )
    payload = service.query("how tax is calculated", intent="code_completion", top_k=3, generate=True)

    assert payload["generation"]["enabled"] is True
    assert payload["generation"]["used"] is True
    assert payload["generation"]["model_id"] == "fake-model"
    assert "Generated answer" in payload["generation"]["answer"]
    assert payload["generation"]["citations"][0]["path"] == "src/tax.py"

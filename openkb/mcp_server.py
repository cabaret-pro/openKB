from __future__ import annotations

from typing import Any, Literal

from openkb.embeddings.base import Embedder
from openkb.generation.base import TextGenerator
from openkb.kb.base import KnowledgeBase

Intent = Literal["code_completion", "business_logic", "general"]


class KnowledgeQueryService:
    def __init__(
        self,
        embedder: Embedder,
        knowledge_base: KnowledgeBase,
        generator: TextGenerator | None = None,
        default_generate: bool = False,
    ) -> None:
        self.embedder = embedder
        self.knowledge_base = knowledge_base
        self.generator = generator
        self.default_generate = default_generate

    def query(
        self,
        query: str,
        intent: Intent = "general",
        top_k: int = 5,
        generate: bool | None = None,
    ) -> dict[str, Any]:
        vector = self.embedder.embed(query)
        filters = self._filters_for_intent(intent)
        results = self.knowledge_base.query(vector=vector, top_k=top_k, filters=filters)
        serialized_results = [
            {
                "record_id": item.record_id,
                "score": item.score,
                "content": item.content,
                "path": item.metadata.get("path"),
                "source_type": item.metadata.get("source_type"),
                "metadata": item.metadata,
            }
            for item in results
        ]
        effective_generate = self.default_generate if generate is None else generate
        generation_payload = self._generation_payload(
            query=query,
            intent=intent,
            effective_generate=effective_generate,
            serialized_results=serialized_results,
        )
        return {
            "query": query,
            "intent": intent,
            "result_count": len(results),
            "results": serialized_results,
            "generation": generation_payload,
        }

    @staticmethod
    def _filters_for_intent(intent: Intent) -> dict[str, str] | None:
        if intent == "code_completion":
            return {"source_type": "code"}
        if intent == "business_logic":
            return {"source_type": "docs"}
        return None

    def _generation_payload(
        self,
        query: str,
        intent: Intent,
        effective_generate: bool,
        serialized_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        citations = [
            {
                "record_id": item["record_id"],
                "path": item.get("path"),
                "score": item.get("score"),
            }
            for item in serialized_results
        ]
        if not effective_generate:
            return {
                "enabled": False,
                "used": False,
                "model_id": getattr(self.generator, "model_id", None),
                "answer": None,
                "citations": citations,
            }
        if self.generator is None:
            return {
                "enabled": True,
                "used": False,
                "model_id": None,
                "answer": None,
                "citations": citations,
                "warning": "Generation requested but no generator is configured.",
            }
        answer = self.generator.generate(
            query=query,
            intent=intent,
            retrieved_context=serialized_results,
        )
        return {
            "enabled": True,
            "used": True,
            "model_id": self.generator.model_id,
            "answer": answer,
            "citations": citations,
        }


def create_mcp_server(service: KnowledgeQueryService):
    """
    Builds the MCP server and registers KB query tools.
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError("Install the `mcp` package to run the MCP server.") from exc

    mcp = FastMCP("openkb-mcp")

    @mcp.tool()
    def query_knowledge_base(
        query: str,
        intent: Intent = "general",
        top_k: int = 5,
        generate: bool | None = None,
    ) -> dict[str, Any]:
        """
        Query the knowledge base for retrieval, with optional grounded generation.
        """
        return service.query(query=query, intent=intent, top_k=top_k, generate=generate)

    return mcp

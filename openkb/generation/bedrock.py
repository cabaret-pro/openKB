from __future__ import annotations

import json
from typing import Any

import boto3


class BedrockTextGenerator:
    """
    Reference text generation adapter for AWS Bedrock.

    Deterministic local mode enables tests/offline runs without AWS calls.
    """

    def __init__(self, model_id: str, region_name: str, deterministic_local: bool = False) -> None:
        self.model_id = model_id
        self.region_name = region_name
        self.deterministic_local = deterministic_local
        self._client = None if deterministic_local else boto3.client("bedrock-runtime", region_name=region_name)

    def generate(
        self,
        query: str,
        intent: str,
        retrieved_context: list[dict[str, Any]],
    ) -> str:
        if self.deterministic_local:
            return self._local_response(query=query, intent=intent, retrieved_context=retrieved_context)

        prompt = self._prompt(query=query, intent=intent, retrieved_context=retrieved_context)
        response = self._client.invoke_model(  # type: ignore[union-attr]
            modelId=self.model_id,
            body=json.dumps({"inputText": prompt}),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(response["body"].read().decode("utf-8"))
        return self._extract_text(payload)

    @staticmethod
    def _prompt(query: str, intent: str, retrieved_context: list[dict[str, Any]]) -> str:
        context_blocks = []
        for idx, item in enumerate(retrieved_context, start=1):
            path = item.get("path") or "unknown"
            score = item.get("score")
            content = item.get("content", "")
            context_blocks.append(f"[{idx}] path={path} score={score}\n{content}")
        joined_context = "\n\n".join(context_blocks)
        return (
            f"You are grounded on retrieved knowledge base chunks.\n"
            f"Intent: {intent}\n"
            f"User query: {query}\n\n"
            f"Retrieved context:\n{joined_context}\n\n"
            "Return a concise answer that stays faithful to context."
        )

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        # Keep parser lenient across model response shapes.
        for key in ("outputText", "completion", "text"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        # Fallback: some models nest content arrays.
        content = payload.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        return text.strip()
        raise ValueError("Unable to parse generated text from Bedrock response.")

    @staticmethod
    def _local_response(query: str, intent: str, retrieved_context: list[dict[str, Any]]) -> str:
        sources = [ctx.get("path", "unknown") for ctx in retrieved_context[:3]]
        return (
            f"[local-generated] Intent={intent}. "
            f"Answer grounded on {len(retrieved_context)} retrieved chunks from {sources}. "
            f"Query: {query}"
        )

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import boto3

from openkb.domain.models import KnowledgeRecord, RetrievalResult


class OpenSearchServerlessKnowledgeBase:
    """
    Vector store implementation for Amazon OpenSearch Serverless.

    This implementation is intentionally infrastructure-friendly:
    it uses signed requests via AWS SDK primitives, and is designed
    as a reference adapter users can extend.
    """

    def __init__(
        self,
        collection_endpoint: str,
        index_name: str,
        region_name: str,
        embedding_dimensions: int,
        dry_run: bool = False,
    ) -> None:
        self.collection_endpoint = collection_endpoint.rstrip("/")
        self.index_name = index_name
        self.region_name = region_name
        self.embedding_dimensions = embedding_dimensions
        self.dry_run = dry_run
        self._session = boto3.Session(region_name=region_name)

    def upsert_many(self, records: list[KnowledgeRecord]) -> int:
        if not records:
            return 0
        if self.dry_run:
            return len(records)

        bulk_lines: list[str] = []
        for record in records:
            bulk_lines.append(json.dumps({"index": {"_index": self.index_name, "_id": record.record_id}}))
            bulk_lines.append(json.dumps(asdict(record)))

        body = "\n".join(bulk_lines) + "\n"
        response = self._signed_request(method="POST", path="/_bulk", body=body)
        if response.get("errors"):
            raise RuntimeError("OpenSearch bulk upsert returned errors.")
        return len(records)

    def query(
        self,
        vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievalResult]:
        payload: dict[str, Any] = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": vector,
                        "k": top_k,
                    }
                }
            },
        }
        if filters:
            payload["query"] = {
                "bool": {
                    "must": [payload["query"]],
                    "filter": [{"term": {f"metadata.{k}.keyword": v}} for k, v in filters.items()],
                }
            }

        if self.dry_run:
            return []

        response = self._signed_request(
            method="GET",
            path=f"/{self.index_name}/_search",
            body=json.dumps(payload),
        )
        hits = response.get("hits", {}).get("hits", [])
        return [
            RetrievalResult(
                record_id=hit["_id"],
                score=float(hit["_score"]),
                content=hit["_source"]["content"],
                metadata=hit["_source"].get("metadata", {}),
            )
            for hit in hits
        ]

    def create_index_if_missing(self) -> None:
        mapping = {
            "settings": {"index": {"knn": True}},
            "mappings": {
                "properties": {
                    "record_id": {"type": "keyword"},
                    "content": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.embedding_dimensions,
                    },
                    "metadata": {"type": "object", "dynamic": True},
                }
            },
        }
        if self.dry_run:
            return
        self._signed_request(method="PUT", path=f"/{self.index_name}", body=json.dumps(mapping))

    def _signed_request(self, method: str, path: str, body: str) -> dict[str, Any]:
        """
        Placeholder for AWS SigV4 signed HTTPS requests to OpenSearch.

        This is intentionally minimal for OSS framework scaffolding.
        Projects can replace this with `opensearch-py` + AWSV4SignerAuth
        or custom signed requests.
        """
        raise NotImplementedError(
            "Implement signed requests for your runtime. This framework intentionally leaves runtime auth wiring to integrators."
        )

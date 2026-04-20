import hashlib
import json
from collections.abc import Sequence

import boto3


class BedrockEmbedder:
    """
    AWS Bedrock embeddings wrapper.

    By default this class can operate in deterministic local mode
    so contributors can run tests without AWS credentials.
    """

    def __init__(self, model_id: str, region_name: str, deterministic_local: bool = False) -> None:
        self.model_id = model_id
        self.region_name = region_name
        self.deterministic_local = deterministic_local
        self._client = None if deterministic_local else boto3.client("bedrock-runtime", region_name=region_name)

    def embed(self, text: str) -> list[float]:
        if self.deterministic_local:
            return self._hash_embedding(text)

        response = self._client.invoke_model(  # type: ignore[union-attr]
            modelId=self.model_id,
            body=json.dumps({"inputText": text}),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(response["body"].read().decode("utf-8"))
        # The exact response key can vary by model family; keep it generic.
        # Replace with model-specific parsing in production.
        if "embedding" not in payload:
            raise ValueError("Bedrock response did not contain an embedding field.")
        return self._parse_embedding(payload)

    @staticmethod
    def _hash_embedding(text: str, dimensions: int = 32) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals: Sequence[int] = list(digest) * ((dimensions // len(digest)) + 1)
        return [v / 255.0 for v in vals[:dimensions]]

    @staticmethod
    def _parse_embedding(payload: dict) -> list[float]:
        values = [float(value) for value in payload.get("embedding", [])]
        if not values:
            raise ValueError("Parsed embedding vector is empty.")
        return values

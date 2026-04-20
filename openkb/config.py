from pydantic import BaseModel, Field


class AWSConfig(BaseModel):
    region_name: str = Field(default="us-east-1")
    bedrock_model_id: str = Field(default="amazon.titan-embed-text-v2:0")
    bedrock_generation_model_id: str = Field(default="amazon.titan-text-lite-v1")
    opensearch_collection_endpoint: str = Field(default="https://example.us-east-1.aoss.amazonaws.com")
    opensearch_index_name: str = Field(default="openkb")
    embedding_dimensions: int = Field(default=1024)


class IngestionConfig(BaseModel):
    source_root: str = Field(default=".")
    max_lines_per_chunk: int = Field(default=80)
    overlap_lines: int = Field(default=12)

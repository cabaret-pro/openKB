# OpenKB Architecture

## Pipeline

`source documents -> ingestion/chunking -> embeddings -> vector KB -> MCP query tool`

## Components

- **Source Discovery**
  - Scans repository path for code and documentation formats
  - Emits normalized `SourceDocument` objects

- **Chunking**
  - Uses overlap-aware line chunking to preserve context continuity
  - Configurable chunk size and overlap

- **Embedding**
  - Default AWS provider: Bedrock embeddings
  - Local deterministic mode available for tests and offline dev

- **Knowledge Base**
  - Primary AWS vector backend: OpenSearch Serverless
  - `KnowledgeBase` protocol allows custom adapters (Aurora pgvector, DynamoDB + ANN service, etc.)

- **MCP Query Tool**
  - `query_knowledge_base(query, intent, top_k)` tool
  - Intent-aware filtering:
    - `code_completion` -> `source_type=code`
    - `business_logic` -> `source_type=docs`
    - `general` -> no source-type filter

## Why this shape

- Keeps ingestion and retrieval independent from deployment method
- Allows teams to swap embedding model or vector store without changing tool contracts
- Supports OSS consumption while still aligning to AWS-managed infrastructure

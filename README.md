# OpenKB Framework (AWS + MCP)

OpenKB is an open-source framework that ingests **source code + documentation** into an AWS-hosted vector knowledge base and exposes retrieval + optional generation through an **MCP tool**.

Architecture flow:

1. Source documents (`code`, `docs`)
2. Ingestion + chunking + embedding (AWS Bedrock)
3. Knowledge base storage (Amazon OpenSearch Serverless)
4. MCP tool query endpoint for code completion and business-logic context (with optional grounded generation)

> This repository is intentionally framework-first. It does **not** deploy infrastructure by default. It provides reusable components, reference infrastructure templates, and extension points for your environment.

## What is included

- `openkb/ingest`: source discovery and chunking logic
- `openkb/embeddings`: embedding adapter(s), including Bedrock wrapper
- `openkb/generation`: optional answer generation adapters (Bedrock reference)
- `openkb/kb`: vector store adapter interface and OpenSearch Serverless reference adapter
- `openkb/kb/memory.py`: local in-memory vector store for dry runs/tests
- `openkb/pipeline.py`: ingestion orchestrator
- `openkb/mcp_server.py`: MCP tool registration and query service
- `infrastructure/cloudformation`: AWS reference template (non-deployed)
- `tests/`: unit tests for chunking, ingestion, and MCP query behavior

## Quick start

### 1) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2) Dry-run ingestion (no AWS calls)

```bash
python -m openkb.cli ingest --source-root . --dry-run
```

### 3) Run MCP server (dry-run mode)

```bash
python -m openkb.cli serve-mcp --dry-run
```

This exposes a `query_knowledge_base` tool with:

- `query`: user prompt/question
- `intent`: `code_completion` | `business_logic` | `general`
- `top_k`: number of retrieval results
- `generate`: `true/false` override for optional generated answer

In dry-run mode, OpenKB uses deterministic embeddings + an in-memory KB adapter so contributors can develop and test without AWS credentials.

For MCP clients that use JSON server configs, see `examples/mcp-server.json`.

### Generation mode toggle

- Default behavior is retrieval-only.
- Start MCP server with generation enabled by default:

```bash
python -m openkb.cli serve-mcp --dry-run --enable-generation
```

- You can still override per request using `generate=true` or `generate=false` in `query_knowledge_base`.

## Integration notes

- Replace `OpenSearchServerlessKnowledgeBase._signed_request()` with your preferred signed OpenSearch client implementation (for example `opensearch-py` with AWS signer auth).
- Bedrock response formats can vary by embedding model; customize parsing in `BedrockEmbedder`.
- Extend metadata filters to support repository, branch, team, service, tenant, and ACL dimensions.

## Testing

```bash
pytest
```

## Project goal

Provide a reusable, OSS foundation for:

- Code-aware completion context retrieval
- Business logic and domain policy grounding from docs
- MCP-native tool interfaces usable by coding assistants

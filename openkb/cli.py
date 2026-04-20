import argparse

from openkb.config import AWSConfig, IngestionConfig
from openkb.embeddings.bedrock import BedrockEmbedder
from openkb.generation.bedrock import BedrockTextGenerator
from openkb.ingest.sources import discover_source_documents
from openkb.kb.memory import InMemoryKnowledgeBase
from openkb.kb.opensearch_vector import OpenSearchServerlessKnowledgeBase
from openkb.mcp_server import KnowledgeQueryService, create_mcp_server
from openkb.pipeline import KnowledgeIngestionPipeline


def _build_runtime(dry_run: bool, default_generate: bool):
    aws = AWSConfig()
    ing = IngestionConfig()

    embedder = BedrockEmbedder(
        model_id=aws.bedrock_model_id,
        region_name=aws.region_name,
        deterministic_local=dry_run,
    )
    kb = (
        InMemoryKnowledgeBase()
        if dry_run
        else OpenSearchServerlessKnowledgeBase(
            collection_endpoint=aws.opensearch_collection_endpoint,
            index_name=aws.opensearch_index_name,
            region_name=aws.region_name,
            embedding_dimensions=aws.embedding_dimensions,
            dry_run=False,
        )
    )
    pipeline = KnowledgeIngestionPipeline(
        embedder=embedder,
        knowledge_base=kb,
        max_lines_per_chunk=ing.max_lines_per_chunk,
        overlap_lines=ing.overlap_lines,
    )
    generator = BedrockTextGenerator(
        model_id=aws.bedrock_generation_model_id,
        region_name=aws.region_name,
        deterministic_local=dry_run,
    )
    service = KnowledgeQueryService(
        embedder=embedder,
        knowledge_base=kb,
        generator=generator,
        default_generate=default_generate,
    )
    return pipeline, service, ing


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenKB framework CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest code and docs into the knowledge base")
    ingest_parser.add_argument("--source-root", default=".", help="Source directory for code/docs")
    ingest_parser.add_argument("--dry-run", action="store_true", help="Run without AWS calls")

    serve_parser = subparsers.add_parser("serve-mcp", help="Run MCP query server")
    serve_parser.add_argument("--dry-run", action="store_true", help="Run with local deterministic embeddings")
    serve_parser.add_argument(
        "--enable-generation",
        action="store_true",
        help="Enable generated responses by default (can still be overridden per query).",
    )
    serve_parser.add_argument(
        "--disable-generation",
        action="store_true",
        help="Disable generated responses by default.",
    )

    args = parser.parse_args()
    default_generate = bool(
        getattr(args, "enable_generation", False) and not getattr(args, "disable_generation", False)
    )
    pipeline, service, _ = _build_runtime(dry_run=args.dry_run, default_generate=default_generate)

    if args.command == "ingest":
        docs = discover_source_documents(args.source_root)
        inserted = pipeline.ingest_documents(docs)
        print(f"Ingested {inserted} chunks from {len(docs)} source documents.")
        return

    mcp_server = create_mcp_server(service)
    mcp_server.run()


if __name__ == "__main__":
    main()

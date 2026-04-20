from hashlib import sha1

from openkb.domain.models import KnowledgeRecord, SourceDocument
from openkb.embeddings.base import Embedder
from openkb.ingest.chunker import chunk_text
from openkb.kb.base import KnowledgeBase


class KnowledgeIngestionPipeline:
    def __init__(
        self,
        embedder: Embedder,
        knowledge_base: KnowledgeBase,
        max_lines_per_chunk: int = 80,
        overlap_lines: int = 12,
    ) -> None:
        self.embedder = embedder
        self.knowledge_base = knowledge_base
        self.max_lines_per_chunk = max_lines_per_chunk
        self.overlap_lines = overlap_lines

    def ingest_documents(self, documents: list[SourceDocument]) -> int:
        records: list[KnowledgeRecord] = []

        for document in documents:
            chunks = chunk_text(
                document.content,
                max_lines=self.max_lines_per_chunk,
                overlap_lines=self.overlap_lines,
            )
            for idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue

                record_id = sha1(f"{document.source_id}:{idx}:{chunk}".encode("utf-8")).hexdigest()
                embedding = self.embedder.embed(chunk)
                records.append(
                    KnowledgeRecord(
                        record_id=record_id,
                        content=chunk,
                        embedding=embedding,
                        metadata={
                            "source_id": document.source_id,
                            "path": document.path,
                            "source_type": document.source_type,
                            "chunk_index": idx,
                        },
                    )
                )
        return self.knowledge_base.upsert_many(records)

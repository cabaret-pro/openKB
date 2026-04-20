from pathlib import Path

from openkb.domain.models import SourceDocument

SUPPORTED_DOC_SUFFIXES = {".md", ".mdx", ".txt", ".rst"}
SUPPORTED_CODE_SUFFIXES = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".go",
    ".java",
    ".cs",
    ".rb",
    ".rs",
    ".php",
    ".kt",
    ".swift",
}


def discover_source_documents(root_path: str) -> list[SourceDocument]:
    root = Path(root_path)
    if not root.exists():
        return []

    documents: list[SourceDocument] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts:
            continue

        suffix = path.suffix.lower()
        source_type = None
        if suffix in SUPPORTED_CODE_SUFFIXES:
            source_type = "code"
        elif suffix in SUPPORTED_DOC_SUFFIXES:
            source_type = "docs"

        if not source_type:
            continue

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        rel = str(path.relative_to(root))
        documents.append(
            SourceDocument(
                source_id=rel.replace("/", "__"),
                path=rel,
                content=content,
                source_type=source_type,
            )
        )
    return documents

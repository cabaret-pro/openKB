def chunk_text(text: str, max_lines: int = 80, overlap_lines: int = 12) -> list[str]:
    if not text:
        return []
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return [text]

    step = max(1, max_lines - overlap_lines)
    chunks: list[str] = []
    for start in range(0, len(lines), step):
        end = start + max_lines
        chunk_lines = lines[start:end]
        if not chunk_lines:
            continue
        chunks.append("\n".join(chunk_lines))
        if end >= len(lines):
            break
    return chunks

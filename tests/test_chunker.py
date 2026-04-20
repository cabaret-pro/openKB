from openkb.ingest.chunker import chunk_text


def test_chunk_text_produces_overlap():
    source = "\n".join([f"line {i}" for i in range(1, 21)])
    chunks = chunk_text(source, max_lines=5, overlap_lines=2)

    assert len(chunks) > 1
    assert "line 5" in chunks[0]
    assert "line 4" in chunks[1]


def test_chunk_text_for_short_input_returns_single_chunk():
    source = "one\ntwo\nthree"
    chunks = chunk_text(source, max_lines=10, overlap_lines=2)

    assert chunks == [source]

def test_chunking():
    from src.ingest import chunk_text
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, size=3)
    assert chunks[0] == "one two three"
    assert len(chunks) == 4

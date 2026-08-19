from parsers.text_chunker import chunk_page_text


def test_chunk_page_text_basic():
    text = "This is a sentence. " * 100
    chunks = chunk_page_text("doc1", "some.pdf", 1, text)

    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c["doc_id"] == "doc1"
        assert c["source_path"] == "some.pdf"
        assert c["page_num"] == 1
        assert c["chunk_index"] == i
        assert c["text"]


def test_chunk_page_text_empty():
    assert chunk_page_text("doc1", "some.pdf", 1, "") == []
    assert chunk_page_text("doc1", "some.pdf", 1, "   ") == []


def test_chunk_page_text_short_single_chunk():
    chunks = chunk_page_text("doc1", "some.pdf", 3, "Just one short sentence.")
    assert len(chunks) == 1
    assert chunks[0]["page_num"] == 3

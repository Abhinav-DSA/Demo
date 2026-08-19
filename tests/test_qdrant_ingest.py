"""
Requires a running Qdrant instance (docker-compose up -d). Tests are
skipped automatically if QDRANT_URL isn't reachable, so `pytest` still
passes cleanly in an environment with no Qdrant running.
"""
import pytest

from embeddings.text_embedder import embed_texts
from vectorstore.qdrant_client import get_client, upsert_text_points, search_text


def qdrant_available() -> bool:
    try:
        get_client()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not qdrant_available(), reason="Qdrant is not reachable at QDRANT_URL")


def test_upsert_and_search_text():
    chunk = {
        "doc_id": "test-doc",
        "source_path": "test.pdf",
        "page_num": 1,
        "chunk_index": 0,
        "text": "The quick brown fox jumps over the lazy dog.",
    }
    vector = embed_texts([chunk["text"]])
    upsert_text_points([chunk], vector)

    query_vector = embed_texts(["quick brown fox"])[0]
    results = search_text(query_vector, limit=3)

    assert len(results) > 0
    assert any(r.payload.get("doc_id") == "test-doc" for r in results)

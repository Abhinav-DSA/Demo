"""
Day 6 — Graph nodes.

Each function takes the current IngestState and returns a dict of the
keys it updates. Kept thin on purpose — all real logic lives in
parsers/, embeddings/, and vectorstore/ so nodes stay easy to test
and reorder.
"""
from graph.state import IngestState
from parsers.pdf_parser import parse_pdf
from parsers.text_chunker import chunk_page_text
from parsers.image_extractor import save_page_images
from embeddings.text_embedder import embed_texts
from embeddings.image_embedder import embed_images
from vectorstore.qdrant_client import upsert_text_points, upsert_image_points


def parse_pdf_node(state: IngestState) -> dict:
    parsed = parse_pdf(state["pdf_path"])
    pages = [
        {"page_num": p.page_num, "text": p.text, "images": p.images}
        for p in parsed.pages
    ]
    return {"doc_id": parsed.doc_id, "pages": pages, "status": "parsed"}


def chunk_text_node(state: IngestState) -> dict:
    doc_id = state["doc_id"]
    source_path = state["pdf_path"]
    all_chunks = []
    for page in state["pages"]:
        all_chunks.extend(chunk_page_text(doc_id, source_path, page["page_num"], page["text"]))
    return {"text_chunks": all_chunks, "status": "chunked"}


def extract_images_node(state: IngestState) -> dict:
    doc_id = state["doc_id"]
    all_images = []
    for page in state["pages"]:
        if page["images"]:
            all_images.extend(save_page_images(doc_id, page["page_num"], page["images"]))
    return {"images": all_images, "status": "images_extracted"}


def embed_text_node(state: IngestState) -> dict:
    texts = [c["text"] for c in state.get("text_chunks", [])]
    vectors = embed_texts(texts)
    return {"text_vectors": vectors, "status": "text_embedded"}


def embed_images_node(state: IngestState) -> dict:
    paths = [img["path"] for img in state.get("images", [])]
    vectors = embed_images(paths)
    return {"image_vectors": vectors, "status": "images_embedded"}


def upsert_node(state: IngestState) -> dict:
    upsert_text_points(state.get("text_chunks", []), state.get("text_vectors", []))
    upsert_image_points(state.get("images", []), state.get("image_vectors", []))
    return {"status": "done"}

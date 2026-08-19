"""
Day 3 — Text chunking.

Splits a page's raw text into overlapping chunks and attaches metadata
(doc_id, source_path, page_num, chunk_index) to every chunk so any result
retrieved later can be traced back to the exact source page.
"""
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings


def chunk_page_text(
    doc_id: str,
    source_path: str,
    page_num: int,
    text: str,
) -> List[Dict[str, Any]]:
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(text)

    chunks = []
    for idx, piece in enumerate(pieces):
        piece = piece.strip()
        if not piece:
            continue
        chunks.append({
            "doc_id": doc_id,
            "source_path": source_path,
            "page_num": page_num,
            "chunk_index": idx,
            "text": piece,
        })
    return chunks

"""
Day 6 — Shared state for the ingestion graph.

Every node reads from and returns a partial update to this TypedDict.
total=False lets each node return only the keys it actually updates.
"""
from typing import TypedDict, List, Dict, Any


class IngestState(TypedDict, total=False):
    pdf_path: str
    doc_id: str
    pages: List[Dict[str, Any]]
    text_chunks: List[Dict[str, Any]]
    images: List[Dict[str, Any]]
    text_vectors: List[List[float]]
    image_vectors: List[List[float]]
    status: str
    error: str

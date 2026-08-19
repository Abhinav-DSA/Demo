"""
Day 5 — Qdrant upsert / search layer.

Every point gets a deterministic UUID derived from (doc_id, page_num,
modality, index-within-page). Re-running ingestion on the same PDF
therefore UPDATES existing points instead of creating duplicates.
"""
import uuid
from functools import lru_cache
from typing import List, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from config import settings
from vectorstore.schema import create_collection_if_not_exists


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    create_collection_if_not_exists(client)
    return client


def _deterministic_id(*parts) -> str:
    name = "-".join(str(p) for p in parts)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def upsert_text_points(chunks: List[Dict[str, Any]], vectors: List[List[float]]) -> None:
    if not chunks:
        return
    client = get_client()
    points = []
    for chunk, vector in zip(chunks, vectors):
        point_id = _deterministic_id(chunk["doc_id"], chunk["page_num"], "text", chunk["chunk_index"])
        points.append(PointStruct(
            id=point_id,
            vector={"text": vector},
            payload={
                "modality": "text",
                "doc_id": chunk["doc_id"],
                "source_path": chunk["source_path"],
                "page_num": chunk["page_num"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
            },
        ))
    client.upsert(collection_name=settings.collection_name, points=points)


def upsert_image_points(images: List[Dict[str, Any]], vectors: List[List[float]]) -> None:
    if not images:
        return
    client = get_client()
    points = []
    for img, vector in zip(images, vectors):
        point_id = _deterministic_id(img["doc_id"], img["page_num"], "image", img["path"])
        points.append(PointStruct(
            id=point_id,
            vector={"image": vector},
            payload={
                "modality": "image",
                "doc_id": img["doc_id"],
                "page_num": img["page_num"],
                "path": img["path"],
                "width": img.get("width"),
                "height": img.get("height"),
            },
        ))
    client.upsert(collection_name=settings.collection_name, points=points)


def search_text(query_vector: List[float], limit: int = 5):
    client = get_client()
    return client.query_points(
        collection_name=settings.collection_name,
        query=query_vector,
        using="text",
        limit=limit,
    ).points


def search_images_by_text(query_vector: List[float], limit: int = 5):
    """query_vector must come from embed_query_text_for_image_search (CLIP text tower)."""
    client = get_client()
    return client.query_points(
        collection_name=settings.collection_name,
        query=query_vector,
        using="image",
        limit=limit,
    ).points


def get_collection_stats() -> Dict[str, Any]:
    client = get_client()
    info = client.get_collection(settings.collection_name)
    return {
        "points_count": info.points_count,
        "status": str(info.status),
    }

"""
Day 1 — Qdrant collection schema.

One collection holds BOTH modalities using named vectors: a "text" vector
(from SentenceTransformers) and an "image" vector (from CLIP). This avoids
needing two separate collections or a lossy shared-dimension projection.
"""
from qdrant_client.models import VectorParams, Distance

from config import settings

VECTORS_CONFIG = {
    "text": VectorParams(size=settings.text_vector_size, distance=Distance.COSINE),
    "image": VectorParams(size=settings.image_vector_size, distance=Distance.COSINE),
}


def create_collection_if_not_exists(client) -> str:
    existing = [c.name for c in client.get_collections().collections]
    if settings.collection_name not in existing:
        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VECTORS_CONFIG,
        )
    return settings.collection_name

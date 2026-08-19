"""
Day 4 — Text embedding.

Wraps a SentenceTransformers model. Loaded once and cached (lru_cache)
so repeated calls across the ingestion graph don't reload the model
from disk every time.
"""
from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer

from config import settings


@lru_cache(maxsize=1)
def get_text_model() -> SentenceTransformer:
    return SentenceTransformer(settings.text_model_name)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Batch-embeds a list of text strings. Returns L2-normalized vectors
    (so cosine similarity in Qdrant behaves as expected)."""
    if not texts:
        return []
    model = get_text_model()
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()

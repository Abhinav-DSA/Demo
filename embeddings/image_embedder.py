"""
Day 4 — Image embedding.

Wraps a CLIP model/processor. CLIP maps images AND text into the same
vector space, which is what makes text -> image search possible later
(see embed_query_text_for_image_search, used by the Streamlit search tab).
"""
from functools import lru_cache
from typing import List

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from config import settings


@lru_cache(maxsize=1)
def get_clip():
    model = CLIPModel.from_pretrained(settings.image_model_name)
    processor = CLIPProcessor.from_pretrained(settings.image_model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, processor, device


def _as_tensor(output):
    """
    transformers 4.x: get_image_features()/get_text_features() return a plain
    torch.Tensor directly.
    transformers 5.x: they return a BaseModelOutputWithPooling wrapper object
    instead. This helper unwraps it so the rest of the code works on either
    version without caring which one is installed.
    """
    if torch.is_tensor(output):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    raise TypeError(f"Unexpected CLIP output type: {type(output)}")


def embed_images(image_paths: List[str]) -> List[List[float]]:
    """Batch-embeds images from disk paths. Returns L2-normalized vectors."""
    if not image_paths:
        return []

    model, processor, device = get_clip()
    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = processor(images=images, return_tensors="pt").to(device)

    with torch.no_grad():
        features = _as_tensor(model.get_image_features(**inputs))
        features = features / features.norm(p=2, dim=-1, keepdim=True)

    return features.cpu().numpy().tolist()


def embed_query_text_for_image_search(query: str) -> List[float]:
    """
    Embeds a text query into CLIP's shared text/image space so it can be
    used to search the 'image' named vector in Qdrant (text -> image search).
    This is a different embedding than embed_texts() in text_embedder.py,
    which uses a separate SentenceTransformers model for the 'text' vector.
    """
    model, processor, device = get_clip()
    inputs = processor(text=[query], return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        features = _as_tensor(model.get_text_features(**inputs))
        features = features / features.norm(p=2, dim=-1, keepdim=True)

    return features.cpu().numpy().tolist()[0]
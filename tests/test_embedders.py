"""
Note: these tests download real models on first run (SentenceTransformers
and CLIP weights). That first run will be slow / needs internet access;
subsequent runs use the local HuggingFace cache.
"""
import pytest
from PIL import Image

from config import settings
from embeddings.text_embedder import embed_texts
from embeddings.image_embedder import embed_images


def test_embed_texts_dimension():
    vectors = embed_texts(["hello world", "another sentence"])
    assert len(vectors) == 2
    assert len(vectors[0]) == settings.text_vector_size


def test_embed_texts_empty():
    assert embed_texts([]) == []


@pytest.fixture
def sample_image_path(tmp_path):
    img_path = tmp_path / "test.png"
    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    img.save(img_path)
    return str(img_path)


def test_embed_images_dimension(sample_image_path):
    vectors = embed_images([sample_image_path])
    assert len(vectors) == 1
    assert len(vectors[0]) == settings.image_vector_size


def test_embed_images_empty():
    assert embed_images([]) == []

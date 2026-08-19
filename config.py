"""
Centralized configuration for the multimodal ingestion pipeline.
Loads from environment variables / .env file so nothing is hardcoded.
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Settings:
    # Qdrant
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "") or None
    collection_name: str = os.getenv("COLLECTION_NAME", "multimodal_docs")

    # Embedding models
    text_model_name: str = os.getenv("TEXT_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    image_model_name: str = os.getenv("IMAGE_MODEL_NAME", "openai/clip-vit-base-patch32")
    text_vector_size: int = int(os.getenv("TEXT_VECTOR_SIZE", "384"))
    image_vector_size: int = int(os.getenv("IMAGE_VECTOR_SIZE", "512"))

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Image filtering (skip tiny/decorative images like icons and rule lines)
    min_image_width: int = int(os.getenv("MIN_IMAGE_WIDTH", "50"))
    min_image_height: int = int(os.getenv("MIN_IMAGE_HEIGHT", "50"))

    # Paths
    raw_pdf_dir: str = os.getenv("RAW_PDF_DIR", "data/raw_pdfs")
    extracted_images_dir: str = os.getenv("EXTRACTED_IMAGES_DIR", "data/extracted_images")


settings = Settings()

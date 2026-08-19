"""
Day 2 — Image extraction.

Takes the raw image bytes pulled out by pdf_parser.py, filters out
tiny/decorative images (icons, bullet dots, thin rule lines), and saves
the remaining valid images to disk with traceable filenames.
"""
import io
import os
from typing import List, Dict, Any

from PIL import Image

from config import settings


def is_valid_image(width: int, height: int) -> bool:
    """Reject images too small to carry meaningful visual content."""
    return width >= settings.min_image_width and height >= settings.min_image_height


def save_page_images(
    doc_id: str,
    page_num: int,
    images: List[Dict[str, Any]],
    output_dir: str = None,
) -> List[Dict[str, Any]]:
    """
    Saves valid images for a single page to <output_dir>/<doc_id>/pageN_imgM.ext
    and returns metadata dicts ready for embedding + Qdrant upsert.
    """
    output_dir = output_dir or settings.extracted_images_dir
    doc_dir = os.path.join(output_dir, doc_id)
    os.makedirs(doc_dir, exist_ok=True)

    saved = []
    for img in images:
        width, height = img.get("width", 0), img.get("height", 0)
        if not is_valid_image(width, height):
            continue

        raw_bytes = img.get("bytes")
        if not raw_bytes:
            continue

        ext = img.get("ext", "png")
        filename = f"page{page_num}_img{img['img_index']}.{ext}"
        filepath = os.path.join(doc_dir, filename)

        try:
            pil_image = Image.open(io.BytesIO(raw_bytes))
            pil_image.convert("RGB").save(filepath)
        except Exception:
            # Corrupt / unsupported image stream — skip rather than crash the run.
            continue

        saved.append({
            "doc_id": doc_id,
            "page_num": page_num,
            "path": filepath,
            "width": width,
            "height": height,
        })

    return saved

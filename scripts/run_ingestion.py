"""
Day 7 — Batch ingestion runner.

Walks data/raw_pdfs/ (configurable via RAW_PDF_DIR in .env) and ingests
every PDF found, logging progress and continuing past individual
failures instead of killing the whole run.

Run from the project root:
    python scripts/run_ingestion.py
"""
import os
import sys
import glob
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings
from graph.build_graph import run_ingestion


def main():
    pdf_dir = settings.raw_pdf_dir
    pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))

    if not pdf_files:
        print(f"No PDFs found in {pdf_dir}. Add some PDFs there and rerun.")
        return

    print(f"Found {len(pdf_files)} PDF(s) in {pdf_dir}")
    results = []

    for pdf_path in pdf_files:
        start = time.time()
        print(f"\n--- Ingesting {pdf_path} ---")
        try:
            final_state = run_ingestion(pdf_path)
            elapsed = time.time() - start
            results.append({
                "pdf": pdf_path,
                "status": final_state.get("status"),
                "text_chunks": len(final_state.get("text_chunks", [])),
                "images": len(final_state.get("images", [])),
                "seconds": round(elapsed, 2),
            })
            print(f"OK  ({elapsed:.2f}s) - {results[-1]['text_chunks']} chunks, {results[-1]['images']} images")
        except Exception as e:
            print(f"FAILED: {pdf_path} -> {e}")
            results.append({"pdf": pdf_path, "status": "failed", "error": str(e)})

    print("\n=== Summary ===")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()

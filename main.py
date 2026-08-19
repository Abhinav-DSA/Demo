"""
Day 7 — CLI entrypoint.

Usage:
    python main.py ingest --path data/raw_pdfs/            # ingest a whole folder
    python main.py ingest --path data/raw_pdfs/report.pdf   # ingest a single file
"""
import argparse
import glob
import os

from graph.build_graph import run_ingestion


def ingest_path(path: str) -> None:
    if os.path.isdir(path):
        pdf_files = sorted(glob.glob(os.path.join(path, "*.pdf")))
    else:
        pdf_files = [path]

    if not pdf_files:
        print(f"No PDF files found at {path}")
        return

    for pdf_file in pdf_files:
        print(f"Ingesting: {pdf_file}")
        try:
            final_state = run_ingestion(pdf_file)
            n_chunks = len(final_state.get("text_chunks", []))
            n_images = len(final_state.get("images", []))
            print(f"  -> done. {n_chunks} text chunks, {n_images} images. status={final_state.get('status')}")
        except Exception as e:
            print(f"  -> FAILED: {e}")


def main():
    parser = argparse.ArgumentParser(description="Multimodal PDF ingestion into Qdrant")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_parser = sub.add_parser("ingest", help="Ingest PDF(s) into Qdrant")
    ingest_parser.add_argument("--path", required=True, help="Path to a PDF file or a directory of PDFs")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_path(args.path)


if __name__ == "__main__":
    main()

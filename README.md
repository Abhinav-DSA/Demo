# Multimodal PDF Ingestion Pipeline — Week 1

A LangGraph-orchestrated pipeline that parses PDFs, chunks text, extracts
images, embeds both modalities, and stores everything in Qdrant using
named vectors — plus a Streamlit app to test it interactively.

## Architecture

```
                     -> chunk_text -> embed_text (SentenceTransformers) ->
START -> parse_pdf                                                          upsert -> Qdrant
                     -> extract_images -> embed_images (CLIP)            ->
## Project structure

```
multimodal-ingestion/
├── .env.example          # copy to .env and adjust
├── docker-compose.yml     # local Qdrant instance
├── requirements.txt
├── config.py              # centralized settings from env vars
├── main.py                # CLI: python main.py ingest --path ...
├── app_streamlit.py        # interactive test UI
├── graph/                 # LangGraph state + nodes + graph builder
│   ├── state.py
│   ├── nodes.py
│   └── build_graph.py
├── parsers/                # PDF -> text/images
│   ├── pdf_parser.py
│   ├── text_chunker.py
│   └── image_extractor.py
├── embeddings/              # text + image embedders
│   ├── text_embedder.py
│   └── image_embedder.py
├── vectorstore/             # Qdrant schema + client wrapper
│   ├── schema.py
│   └── qdrant_client.py
├── data/
│   ├── raw_pdfs/            # put PDFs here for batch ingestion
│   └── extracted_images/    # extracted images land here, per doc_id
├── scripts/
│   └── run_ingestion.py     # batch-ingest everything in data/raw_pdfs/
└── tests/                   # pytest suite, one file per module
```

## Setup

1. **Create a virtual environment and install dependencies**

   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**

   ```bash
   cp .env.example .env
   # edit .env if you need to change ports, model names, chunk size, etc.
   ```

3. **Start Qdrant locally**

   ```bash
   docker-compose up -d
   ```

   Qdrant's dashboard is then available at `http://localhost:6333/dashboard`.

## Running ingestion

**Single file or a whole folder via the CLI:**

```bash
python main.py ingest --path data/raw_pdfs/your_file.pdf
python main.py ingest --path data/raw_pdfs/
```

**Batch script** (walks `data/raw_pdfs/`, logs a summary, keeps going past
individual failures):

```bash
python scripts/run_ingestion.py
```

**Interactive Streamlit tester** (recommended for verifying Week 1 works
end to end — upload a PDF, watch each pipeline stage, inspect extracted
chunks/images, then search):

```bash
streamlit run app_streamlit.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). Use the
**Ingest a PDF** tab to upload a file and run the full pipeline with a live
progress bar, then switch to the **Search** tab to query by text or run a
CLIP text-to-image search over the images you just extracted.

## Running tests

```bash
pytest
```

- `test_pdf_parser.py` and `test_chunker.py` need no external services.
- `test_embedders.py` downloads model weights on first run (needs internet
  the first time; cached afterward).
- `test_qdrant_ingest.py` is skipped automatically if Qdrant isn't running.

## Week 1 build order (for reference)

| Day | What was built |
|-----|-----------------|
| 1 | Repo scaffold, `docker-compose.yml`, `config.py`, Qdrant collection schema (`vectorstore/schema.py`) |
| 2 | `parsers/pdf_parser.py` (text + raw images per page), `parsers/image_extractor.py` (filter + save) |
| 3 | `parsers/text_chunker.py` — chunking with page-level traceable metadata |
| 4 | `embeddings/text_embedder.py`, `embeddings/image_embedder.py` |
| 5 | `vectorstore/qdrant_client.py` — deterministic-ID upsert + search helpers |
| 6 | `graph/state.py`, `graph/nodes.py`, `graph/build_graph.py` — LangGraph wiring with fan-out/fan-in and checkpointing |
| 7 | `main.py`, `scripts/run_ingestion.py`, full test suite, `app_streamlit.py`, this README |

## Notes / next steps (not in Week 1 scope)

- Re-ingesting the same PDF updates existing Qdrant points rather than
  duplicating them (deterministic UUIDs from `doc_id + page + modality + index`).
- Tiny/decorative images (icons, rule lines) are filtered out via
  `MIN_IMAGE_WIDTH` / `MIN_IMAGE_HEIGHT` in `.env`.
- For scanned/image-only PDFs with no extractable text layer, consider
  adding OCR (e.g. Tesseract) or a layout-aware parser (Docling, Marker)
  as a fallback — intentionally out of scope for Week 1 to keep the
  pipeline dependency-light while validating the core architecture.
- The `MemorySaver` checkpointer is in-memory only (fine for local dev/testing).
  Swap in `SqliteSaver` or a Postgres checkpointer for persistence across process restarts.

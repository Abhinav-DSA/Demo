"""
Streamlit tester for the Week 1 multimodal ingestion pipeline.

Run:
    streamlit run app_streamlit.py

Lets you:
  1. Upload a PDF and watch it get parsed, chunked, image-extracted,
     embedded, and upserted into Qdrant step by step.
  2. Search the ingested content by text, or search images using a
     text query (CLIP text-to-image search).
"""
import os
import tempfile

import streamlit as st

from config import settings
from parsers.pdf_parser import parse_pdf
from parsers.text_chunker import chunk_page_text
from parsers.image_extractor import save_page_images
from embeddings.text_embedder import embed_texts
from embeddings.image_embedder import embed_images, embed_query_text_for_image_search
from vectorstore.qdrant_client import (
    upsert_text_points,
    upsert_image_points,
    search_text,
    search_images_by_text,
    get_collection_stats,
)

st.set_page_config(page_title="Multimodal Ingestion Tester", layout="wide")
st.title("Week 1 — Multimodal PDF Ingestion Tester")
st.caption("Upload a PDF to test parsing, chunking, image extraction, embedding, and Qdrant storage end to end.")

with st.sidebar:
    st.header("Qdrant status")
    try:
        stats = get_collection_stats()
        st.success(f"Connected · collection '{settings.collection_name}'")
        st.metric("Points stored", stats["points_count"])
    except Exception as e:
        st.error(f"Cannot reach Qdrant at {settings.qdrant_url}")
        st.code(str(e))
        st.info("Run `docker-compose up -d` in the project root first.")

    st.divider()
    st.caption(f"Text model: `{settings.text_model_name}`")
    st.caption(f"Image model: `{settings.image_model_name}`")
    st.caption(f"Chunk size / overlap: {settings.chunk_size} / {settings.chunk_overlap}")

tab_ingest, tab_search = st.tabs(["Ingest a PDF", "Search"])

# ---------------------------------------------------------------- INGEST TAB
with tab_ingest:
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        if st.button("Run ingestion pipeline", type="primary"):
            progress = st.progress(0, text="Parsing PDF...")

            parsed = parse_pdf(tmp_path)
            doc_id = parsed.doc_id
            progress.progress(15, text="Chunking text...")

            all_chunks = []
            for page in parsed.pages:
                all_chunks.extend(
                    chunk_page_text(doc_id, uploaded_file.name, page.page_num, page.text)
                )
            progress.progress(35, text="Extracting images...")

            all_images = []
            for page in parsed.pages:
                if page.images:
                    all_images.extend(save_page_images(doc_id, page.page_num, page.images))
            progress.progress(55, text="Embedding text chunks...")

            text_vectors = embed_texts([c["text"] for c in all_chunks])
            progress.progress(75, text="Embedding images...")

            image_vectors = embed_images([img["path"] for img in all_images])
            progress.progress(90, text="Upserting into Qdrant...")

            upsert_text_points(all_chunks, text_vectors)
            upsert_image_points(all_images, image_vectors)
            progress.progress(100, text="Done!")

            st.success(f"Ingested '{uploaded_file.name}'  ·  doc_id: {doc_id}")

            col1, col2, col3 = st.columns(3)
            col1.metric("Pages", len(parsed.pages))
            col2.metric("Text chunks", len(all_chunks))
            col3.metric("Images extracted", len(all_images))

            st.subheader("Text chunks (preview)")
            if all_chunks:
                for c in all_chunks[:10]:
                    with st.expander(f"Page {c['page_num']} · chunk {c['chunk_index']}"):
                        st.write(c["text"])
                if len(all_chunks) > 10:
                    st.caption(f"... and {len(all_chunks) - 10} more chunks stored in Qdrant")
            else:
                st.info("No extractable text found in this PDF (might be a scanned/image-only document).")

            st.subheader("Extracted images")
            if all_images:
                img_cols = st.columns(4)
                for i, img in enumerate(all_images):
                    with img_cols[i % 4]:
                        st.image(img["path"], caption=f"Page {img['page_num']}", use_container_width=True)
            else:
                st.info("No images found in this PDF (or all images were below the minimum size filter).")

# ----------------------------------------------------------------- SEARCH TAB
with tab_search:
    st.subheader("Search ingested content")
    query = st.text_input("Enter a search query", placeholder="e.g. quarterly revenue growth")
    search_mode = st.radio("Search mode", ["Text chunks", "Images (text-to-image)"], horizontal=True)
    top_k = st.slider("Number of results", 1, 20, 5)

    if st.button("Search") and query:
        if search_mode == "Text chunks":
            qvec = embed_texts([query])[0]
            results = search_text(qvec, limit=top_k)
            if not results:
                st.info("No text results found. Ingest a PDF first.")
            for r in results:
                st.markdown(
                    f"**score:** {r.score:.4f} · page {r.payload.get('page_num')} · doc `{r.payload.get('doc_id')}`"
                )
                st.write(r.payload.get("text"))
                st.divider()
        else:
            qvec = embed_query_text_for_image_search(query)
            results = search_images_by_text(qvec, limit=top_k)
            if not results:
                st.info("No image results found. Ingest a PDF with images first.")
            else:
                cols = st.columns(4)
                for i, r in enumerate(results):
                    with cols[i % 4]:
                        path = r.payload.get("path")
                        if path and os.path.exists(path):
                            st.image(path, caption=f"score {r.score:.3f}")
                        st.caption(f"page {r.payload.get('page_num')}")

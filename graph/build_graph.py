"""
Day 6 — Graph construction.

Flow:
                        -> chunk_text -> embed_text  ->
    START -> parse_pdf                                  upsert -> END
                        -> extract_images -> embed_images ->

Text and image branches fan out in parallel after parsing (they don't
depend on each other), then join at "upsert", which only runs once both
branches have completed.

A checkpointer is attached so a crashed/interrupted run can resume from
its last completed node instead of reprocessing the whole PDF.
"""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import IngestState
from graph.nodes import (
    parse_pdf_node,
    chunk_text_node,
    extract_images_node,
    embed_text_node,
    embed_images_node,
    upsert_node,
)


def build_ingestion_graph():
    graph = StateGraph(IngestState)

    graph.add_node("parse_pdf", parse_pdf_node)
    graph.add_node("chunk_text", chunk_text_node)
    graph.add_node("extract_images", extract_images_node)
    graph.add_node("embed_text", embed_text_node)
    graph.add_node("embed_images", embed_images_node)
    graph.add_node("upsert", upsert_node)

    graph.add_edge(START, "parse_pdf")

    # Fan out: text and image branches both depend on parse_pdf only.
    graph.add_edge("parse_pdf", "chunk_text")
    graph.add_edge("parse_pdf", "extract_images")

    graph.add_edge("chunk_text", "embed_text")
    graph.add_edge("extract_images", "embed_images")

    # Fan in: upsert waits for both embedding branches to complete.
    graph.add_edge("embed_text", "upsert")
    graph.add_edge("embed_images", "upsert")

    graph.add_edge("upsert", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def run_ingestion(pdf_path: str, thread_id: str = None) -> dict:
    """Runs the full ingestion graph for a single PDF and returns the final state."""
    app = build_ingestion_graph()
    config = {"configurable": {"thread_id": thread_id or pdf_path}}
    final_state = app.invoke({"pdf_path": pdf_path}, config=config)
    return final_state

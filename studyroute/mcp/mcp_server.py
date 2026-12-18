from time import perf_counter

startup_started = perf_counter()

import os
import re

from pathlib import Path
from studyroute.performance import measure, record_timing

with measure("mcp.import.framework"):
    from mcp.server.fastmcp import FastMCP

with measure("mcp.import.classifier"):
    from studyroute.classification.topic_detector import predict_topic

with measure("mcp.import.retrieval"):
    from studyroute.retrieval.vector_store import search_documents
    from studyroute.retrieval.pdf_reader import read_pdf


mcp = FastMCP("StudyRoute")


@mcp.tool()
def topic_detect(question: str) -> dict:
    """Detect the AI topic of a study question."""

    return predict_topic(question)


@mcp.tool()
def doc_search(query: str, topic: str) -> dict:
    """Search lecture notes within the specified AI topic."""

    return {
        "chunks": search_documents(query, topic, top_k=5)
    }


@mcp.tool()
def file_read(file_id: str) -> dict:
    """Read a PDF uploaded in the current session."""

    upload_dir = os.getenv("STUDYROUTE_UPLOAD_DIR")

    if not upload_dir:
        raise ValueError("No upload session is configured.")

    if not re.fullmatch(r"[a-f0-9]{32}", file_id):
        raise ValueError("Invalid file ID.")

    session_dir = Path(upload_dir).resolve()
    file_path = (session_dir / f"{file_id}.pdf").resolve()

    if file_path.parent != session_dir or not file_path.is_file():
        raise FileNotFoundError("Uploaded PDF not found.")

    return {
        "file_id": file_id,
        "text": read_pdf(file_path)
    }


if __name__ == "__main__":
    record_timing("mcp.server.bootstrap", startup_started)
    mcp.run(transport="stdio")

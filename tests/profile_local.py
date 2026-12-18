"""MCP ve RAG sürelerini LLM çağrısı yapmadan karşılaştırır."""

import argparse
import asyncio
import math
import os

from studyroute.mcp.mcp_client import call_tool, open_mcp_session
from studyroute.performance import capture_timings, format_timings, measure
from studyroute.mcp.session_mcp import PersistentMCP


async def retrieve(session):
    question = "Backpropagation sinir ağlarında nasıl uygulanır?"
    prediction = await call_tool(session, "topic_detect", {"question": question})
    result = await call_tool(session, "doc_search", {"query": question, "topic": prediction["topic"]})
    return prediction, result["chunks"]


def verify_retrieval(reference, candidate):
    expected_topic, expected_chunks = reference
    topic, chunks = candidate
    assert topic["topic"] == expected_topic["topic"]
    assert math.isclose(topic["confidence"], expected_topic["confidence"], abs_tol=1e-6)
    assert len(chunks) == len(expected_chunks) == 5
    for expected, actual in zip(expected_chunks, chunks):
        for field in ("chunk_id", "text", "source", "page", "topic"):
            assert expected[field] == actual[field], field
        assert math.isclose(expected["distance"], actual["distance"], abs_tol=1e-6)


async def baseline():
    outputs = []
    for request_number in (1, 2):
        with capture_timings() as profile, measure("local.total"):
            async with open_mcp_session() as session:
                outputs.append(await retrieve(session))
        print(f"\nBefore - request {request_number} (new MCP server)")
        print(format_timings(profile.events))
    verify_retrieval(*outputs)
    return outputs[0]


def main():
    reference = asyncio.run(baseline())
    connection = PersistentMCP()
    try:
        for request_number in (1, 2):
            timings = []
            result = connection.run(retrieve, timings)
            verify_retrieval(reference, result)
            print(f"\nAfter - request {request_number} (reusable MCP server)")
            print(format_timings(timings))
        print("\nRetrieval consistency: passed.")
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached embedding model files.")
    if parser.parse_args().offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    main()

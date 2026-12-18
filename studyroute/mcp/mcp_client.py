from studyroute.paths import PROJECT_ROOT

import asyncio
import json
import os
import sys
import shutil
import tempfile
import uuid

from pathlib import Path
from contextlib import asynccontextmanager
from time import perf_counter

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from studyroute.performance import TIMING_FILE_ENV, current_profile, measure, record_timing


BASE_DIR = PROJECT_ROOT


@asynccontextmanager
async def open_mcp_session(upload_dir=None, timing_file=None):

    started = perf_counter()
    env = {"PYTHONUTF8": "1"}

    if os.getenv("HF_HUB_OFFLINE") == "1":
        env["HF_HUB_OFFLINE"] = "1"

    profile = current_profile()
    if timing_file is not None:
        env[TIMING_FILE_ENV] = str(timing_file)
    elif profile is not None:
        env[TIMING_FILE_ENV] = str(profile.server_file)

    if upload_dir:
        env["STUDYROUTE_UPLOAD_DIR"] = str(upload_dir)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(BASE_DIR / "mcp_server.py")],
        env=env
    )

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()
            record_timing("mcp.startup", started)

            yield session


async def call_tool(session, name, arguments):

    with measure(f"mcp.tool.{name}"):
        result = await session.call_tool(name, arguments)

    if result.isError:
        raise RuntimeError(str(result.content))

    if result.structuredContent is not None:
        return result.structuredContent

    return json.loads(result.content[0].text)







async def test_mcp():

    with tempfile.TemporaryDirectory() as upload_dir:

        file_id = uuid.uuid4().hex

        shutil.copy(
            PROJECT_ROOT / "docs/deep_learning/backprop.pdf",
            Path(upload_dir) / f"{file_id}.pdf"
        )

        async with open_mcp_session(upload_dir) as session:

            tools = await session.list_tools()

            print("MCP araçları:")

            for tool in tools.tools:
                print("-", tool.name)

            question = "Backpropagation sinir ağlarında nasıl uygulanır?"

            prediction = await call_tool(
                session,
                "topic_detect",
                {"question": question}
            )

            print("\nKonu tahmini:", prediction)

            search_result = await call_tool(
                session,
                "doc_search",
                {
                    "query": question,
                    "topic": prediction["topic"]
                }
            )

            print("\nBulunan chunk sayısı:",
                  len(search_result["chunks"]))

            pdf_result = await call_tool(
                session,
                "file_read",
                {"file_id": file_id}
            )

            print("\nPDF karakter sayısı:",
                  len(pdf_result["text"]))


if __name__ == "__main__":
    asyncio.run(test_mcp())

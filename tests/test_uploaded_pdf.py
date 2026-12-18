from studyroute.paths import PROJECT_ROOT

import asyncio
import tempfile
import shutil
import uuid

from pathlib import Path
from studyroute.mcp.mcp_client import open_mcp_session
from studyroute.llm.llm_client import ask_openai


async def main():

    with tempfile.TemporaryDirectory() as upload_dir:

        file_id = uuid.uuid4().hex

        shutil.copy(
            PROJECT_ROOT / "docs/deep_learning/backprop.pdf",
            Path(upload_dir) / f"{file_id}.pdf"
        )

        async with open_mcp_session(upload_dir) as session:

            result = await ask_openai(
                session,
                "Bu PDF içerisinde forward propagation nasıl açıklanmış?",
                file_id=file_id
            )

            print("MCP çağrı sayısı:", result["tool_calls"])

            for tool in result["tool_log"]:
                print("-", tool["name"])

            print("\nCEVAP:\n", result["answer"])


if __name__ == "__main__":
    asyncio.run(main())
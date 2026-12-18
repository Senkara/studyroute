import asyncio

from studyroute.mcp.mcp_client import open_mcp_session
from studyroute.llm.llm_client import ask_claude


async def main():
    question = (
        "Bir sinir ağında backpropagation sırasında "
        "gradyanlar katmanlar arasında nasıl aktarılır?"
    )

    async with open_mcp_session() as session:
        result = await ask_claude(session, question)

        print("Konu:", result["topic"])
        print("MCP çağrı sayısı:", result["tool_calls"])

        for tool in result["tool_log"]:
            print("-", tool["name"])

        print("\nCEVAP:\n", result["answer"])


if __name__ == "__main__":
    asyncio.run(main())
"""An MCP client: starts the server as a background program, lists its tools and calls them.

This is what an AI app does behind the scenes when you connect it to an MCP server.
Run it with:  uv run python -m src.mcp_client_demo
"""

import asyncio
import re
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from src.chunking import LAB


async def main():
    # start "python -m src.mcp_server" in the lab folder and talk to it over stdin/stdout
    server = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"], cwd=str(LAB))
    async with Client(server, read_timeout_seconds=120) as client:
        listing = await client.list_tools()
        print("Tools offered by the server:")
        for tool in listing.tools:
            print(f"  {tool.name}: {tool.description}")
            print(f"    arguments: {list(tool.input_schema['properties'])}")

        result = await client.call_tool("search_ml_articles", {"query": "Who holds the patent on dropout?"})
        text = result.content[0].text
        print(f"\nsearch_ml_articles('Who holds the patent on dropout?') -> {len(text):,} characters")
        print("  articles:", re.findall(r"^\[([^\]]+)\]", text, flags=re.MULTILINE))
        print(
            "  sentence with the answer:", re.search(r"[^.\n]*holds the patent[^.]*\.", text).group().strip()
        )

        result = await client.call_tool("calculate", {"expression": "540 / 175"})
        print("\ncalculate('540 / 175') ->", result.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())

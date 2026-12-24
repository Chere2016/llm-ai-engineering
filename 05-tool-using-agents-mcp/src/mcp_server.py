"""The RAG search as an MCP server, so other AI apps (desktop chat apps, IDE assistants, other agents) can use it.

MCP (Model Context Protocol) is a standard way for an AI app to discover and call tools that live in
another program. This server describes its tools; any MCP client can list them and call them.
Here it talks over stdin/stdout: the client starts this file as a small background program.

  uv run python -m src.mcp_server            (normally started by an MCP client, not by hand)
  uv run python -m src.mcp_client_demo       (a client that starts it, lists the tools and calls one)
"""

import atexit
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download bars in the client's log
os.environ.setdefault("TQDM_DISABLE", "1")

from mcp.server.mcpserver import MCPServer

from src import tools

server = MCPServer(
    name="ml-articles",
    log_level="WARNING",  # only problems, not every request
    instructions="Search 50 Wikipedia articles about machine learning and AI. Answers come with the article title.",
)


@server.tool(
    description="Search 50 Wikipedia articles about machine learning and AI; returns the best 3 passages."
)
def search_ml_articles(query: str) -> str:
    """The same checks and search the agent uses: arguments are validated, long results are cut."""
    return tools.run_tool("rag_search", {"query": query})


@server.tool(description="Work out an arithmetic expression exactly, e.g. '(540 / 175) * 2'.")
def calculate(expression: str) -> str:
    return tools.run_tool("calculator", {"expression": expression})


# save_note is not offered here on purpose: a server should not let other apps change data without a person
# confirming, and this simple server has no way to ask one.

if __name__ == "__main__":
    atexit.register(tools.close)  # close the search index cleanly when the client stops the server
    server.run()  # stdio transport by default

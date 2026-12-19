"""Publication des outils documentaires MAINTiDOC en MCP Streamable HTTP."""

from mcp.server.fastmcp import FastMCP

from maintidoc.mcp import tools

mcp = FastMCP(
    name="maintidoc-documentation",
    host="127.0.0.1",
    port=24001,
    stateless_http=True,
    json_response=True,
)
mcp.tool()(tools.indexer_manuels)
mcp.tool()(tools.rag_multimodal)


def main():
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()

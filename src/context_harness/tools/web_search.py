from __future__ import annotations

import asyncio

from context_harness.tools.base import ToolResult


class WebSearchTool:
    """Searches the web using DuckDuckGo and returns URLs with descriptions."""

    name = "web_search"
    description = "Search the web and return a list of results with titles, URLs, and descriptions"
    parameters: dict = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default: 5)",
            },
        },
        "required": ["query"],
    }

    async def execute(self, query: str = "", max_results: int = 5, **kwargs: object) -> ToolResult:
        if not query:
            return ToolResult(
                tool_name=self.name,
                output="Error: No query provided",
                success=False,
                error="No query provided",
            )

        try:
            from ddgs import DDGS

            results = await asyncio.to_thread(DDGS().text, query, max_results=max_results)

            if not results:
                return ToolResult(
                    tool_name=self.name,
                    output="No results found.",
                    success=True,
                )

            formatted = []
            for r in results:
                formatted.append(
                    f"Title: {r['title']}\n"
                    f"URL: {r['href']}\n"
                    f"Description: {r['body']}"
                )

            output = "\n\n".join(formatted)
            return ToolResult(
                tool_name=self.name,
                output=output,
                success=True,
            )

        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                output=f"Error: {e}",
                success=False,
                error=str(e),
            )

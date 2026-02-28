from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse

import httpx

from context_harness.tools.base import ToolResult


async def _is_url_safe(url: str) -> str | None:
    """Return an error message if the URL targets a blocked address, or None if safe."""
    try:
        parsed = urlparse(url)
    except Exception:
        return "Invalid URL"

    if parsed.scheme not in ("http", "https"):
        return f"Blocked scheme: {parsed.scheme!r}. Only http and https are allowed."

    hostname = parsed.hostname
    if not hostname:
        return "No hostname in URL"

    if hostname in ("localhost",):
        return "Blocked URL: localhost is not allowed"

    try:
        addrinfos = await asyncio.to_thread(socket.getaddrinfo, hostname, None)
    except socket.gaierror:
        return f"Could not resolve hostname: {hostname}"

    for family, _, _, _, sockaddr in addrinfos:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved:
            return f"Blocked URL: resolved to non-public address {ip}"

    return None


class WebFetchTool:
    """Fetches and reads the text content of a URL."""

    name = "web_fetch"
    description = "Fetch a URL and return its readable text content"
    parameters: dict = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The URL to fetch",
            },
            "max_length": {
                "type": "integer",
                "description": "Maximum characters to return (default: 5000)",
            },
        },
        "required": ["url"],
    }

    def __init__(self, max_length: int = 5000) -> None:
        self.max_length = max_length

    async def execute(self, url: str = "", max_length: int | None = None, **kwargs: object) -> ToolResult:
        if not url:
            return ToolResult(
                tool_name=self.name,
                output="Error: No URL provided",
                success=False,
                error="No URL provided",
            )

        ssrf_error = await _is_url_safe(url)
        if ssrf_error:
            return ToolResult(
                tool_name=self.name,
                output=f"Error: {ssrf_error}",
                success=False,
                error=ssrf_error,
            )

        max_len = self.max_length if max_length is None else max_length

        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; context-harness/0.1)"
            }

            async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
                response = await client.get(url, headers=headers)

            if response.status_code != 200:
                error_msg = f"HTTP {response.status_code}: {response.reason_phrase}"
                return ToolResult(
                    tool_name=self.name,
                    output=f"Error: {error_msg}",
                    success=False,
                    error=error_msg,
                )

            content_type = response.headers.get("content-type", "")
            body = response.text

            if "html" in content_type:
                from bs4 import BeautifulSoup

                soup = BeautifulSoup(body, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)
            else:
                text = body

            if len(text) > max_len:
                text = text[:max_len] + "\n\n[truncated]"

            return ToolResult(
                tool_name=self.name,
                output=text,
                success=True,
            )

        except httpx.TimeoutException:
            return ToolResult(
                tool_name=self.name,
                output="Error: Request timed out after 10s",
                success=False,
                error="Request timed out after 10s",
            )
        except httpx.ConnectError as e:
            error_msg = f"Connection error: {e}"
            return ToolResult(
                tool_name=self.name,
                output=f"Error: {error_msg}",
                success=False,
                error=error_msg,
            )
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                output=f"Error: {e}",
                success=False,
                error=str(e),
            )

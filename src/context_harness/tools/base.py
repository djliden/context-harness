from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class ToolResult(BaseModel):
    tool_name: str
    output: str
    success: bool
    error: str | None = None


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str
    parameters: dict  # JSON schema

    async def execute(self, **kwargs: object) -> ToolResult: ...

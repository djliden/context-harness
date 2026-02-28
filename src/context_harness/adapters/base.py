from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from context_harness.core.context import ContextPack


class ModelCapabilities(BaseModel):
    max_context_tokens: int
    supports_caching: bool = False
    supports_tool_calling: bool = True


class UsageRecord(BaseModel):
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float | None = None
    latency_ms: float
    cached_tokens: int = 0


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict


class ModelResponse(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    text: str | None = None
    tool_calls: list[ToolCall] | None = None
    usage: UsageRecord
    finish_reason: str  # "stop", "tool_calls", etc.


@runtime_checkable
class ModelAdapter(Protocol):
    capabilities: ModelCapabilities

    async def complete(self, context_pack: ContextPack) -> ModelResponse: ...


__all__ = [
    "ModelCapabilities",
    "UsageRecord",
    "ToolCall",
    "ModelResponse",
    "ModelAdapter",
]

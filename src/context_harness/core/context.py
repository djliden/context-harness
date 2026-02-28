from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from context_harness.core.events import EventLog, EventType
from context_harness.core.session import SessionState

if TYPE_CHECKING:
    from context_harness.adapters.base import ModelCapabilities
    from context_harness.tools.base import Tool


class ContextMessage(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ContextPack(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: list[ContextMessage]
    tools: list[dict] = Field(default_factory=list)
    session_id: str
    turn_number: int
    token_budget: int
    estimated_tokens: int


class Assembler:
    """Builds a ContextPack from the event log and session state.

    v0 strategy: system prompt + all conversation/tool messages + tool definitions.
    Simple concatenation with no pruning.

    Note: TOOL_CALL events each contain *all* tool_calls for a single model
    response. The ChatLoop logs one TOOL_CALL event per model response (not per
    individual tool call), so each event maps to exactly one assistant message.

    Note: SYSTEM_PROMPT_SET events are not consumed here. The Assembler reads
    the live session_state.system_prompt value, which is always up to date.
    The events exist for audit/replay purposes only.
    """

    def build(
        self,
        event_log: EventLog,
        session_state: SessionState,
        model_capabilities: ModelCapabilities,
        tools: list[Tool],
    ) -> ContextPack:
        messages: list[ContextMessage] = []

        # System prompt
        if session_state.system_prompt:
            messages.append(
                ContextMessage(role="system", content=session_state.system_prompt)
            )

        # Reconstruct message sequence from events
        for event in event_log.messages():
            if event.type == EventType.USER_MESSAGE:
                messages.append(
                    ContextMessage(role="user", content=event.content)
                )
            elif event.type == EventType.ASSISTANT_MESSAGE:
                messages.append(
                    ContextMessage(role="assistant", content=event.content)
                )
            elif event.type == EventType.TOOL_CALL:
                # Tool calls come as assistant messages with tool_calls field.
                # We group consecutive tool_call events into a single assistant
                # message when they share the same turn, but for v0 the loop
                # stores them individually.  The adapter will see the raw
                # tool_calls list stored in event.content.
                #
                # event.content is a dict with:
                #   {"tool_calls": [...], "text": str | None}
                # We only emit a new assistant message if the previous message
                # is not already the assistant tool_calls message for this turn.
                tool_calls_data = event.content
                if isinstance(tool_calls_data, dict) and "tool_calls" in tool_calls_data:
                    messages.append(
                        ContextMessage(
                            role="assistant",
                            content=tool_calls_data.get("text"),
                            tool_calls=tool_calls_data["tool_calls"],
                        )
                    )
                else:
                    # Fallback: treat as a simple assistant message
                    messages.append(
                        ContextMessage(role="assistant", content=str(tool_calls_data))
                    )
            elif event.type == EventType.TOOL_RESULT:
                # event.content is a dict with:
                #   {"tool_call_id": str, "name": str, "output": str}
                result_data = event.content
                messages.append(
                    ContextMessage(
                        role="tool",
                        content=result_data.get("output", ""),
                        tool_call_id=result_data.get("tool_call_id"),
                        name=result_data.get("name"),
                    )
                )

        # Build tool schemas for the model
        tool_schemas = []
        for tool in tools:
            tool_schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
            )

        # Rough token estimate (4 chars ~ 1 token)
        total_chars = sum(len(m.content or "") for m in messages)
        # Account for tool_calls in assistant messages
        for m in messages:
            if m.tool_calls:
                total_chars += len(json.dumps(m.tool_calls))
        # Account for tool schemas
        total_chars += len(json.dumps(tool_schemas))
        estimated_tokens = total_chars // 4

        return ContextPack(
            messages=messages,
            tools=tool_schemas,
            session_id=session_state.session_id,
            turn_number=session_state.turn_count,
            token_budget=model_capabilities.max_context_tokens,
            estimated_tokens=estimated_tokens,
        )


__all__ = [
    "ContextMessage",
    "ContextPack",
    "Assembler",
]

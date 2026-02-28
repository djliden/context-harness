from __future__ import annotations

import json
from typing import Any, Callable

from context_harness.adapters.base import ModelAdapter, ModelResponse
from context_harness.core.context import Assembler, ContextPack
from context_harness.core.events import Event, EventLog, EventType
from context_harness.core.session import SessionState
from context_harness.tools.base import Tool, ToolResult
from context_harness.tracing.logger import TraceLogger


class ChatLoop:
    """Main agent loop: user input -> model call -> tool execution -> response."""

    def __init__(
        self,
        adapter: ModelAdapter,
        assembler: Assembler,
        session: SessionState,
        tracer: TraceLogger,
        tools: list[Tool],
        max_iterations: int = 10,
        on_tool_call: Callable[[str, dict], None] | None = None,
        on_tool_result: Callable[[str, ToolResult], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> None:
        self.adapter = adapter
        self.assembler = assembler
        self.session = session
        self.tracer = tracer
        self.tools = tools
        self.tool_registry: dict[str, Tool] = {t.name: t for t in tools}
        self.event_log = EventLog()
        self._max_iterations = max_iterations
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.on_token = on_token

    def _log_event(self, event_type: EventType, content: Any, metadata: dict | None = None) -> None:
        """Helper to append an event to the log."""
        self.event_log.append(
            Event(
                type=event_type,
                content=content,
                metadata=metadata or {},
                session_id=self.session.session_id,
            )
        )

    async def step(self, user_input: str) -> str:
        """Process one user turn through the full agent loop.

        This may involve multiple model calls if the model requests tool calls.
        Returns the final assistant text response.
        """
        # 1. Log user message event
        self._log_event(EventType.USER_MESSAGE, user_input)

        # 2. Increment turn count
        self.session.turn_count += 1

        return await self._agent_loop()

    async def _agent_loop(self) -> str:
        # LOOP: model call -> tool execution -> repeat
        for iteration in range(self._max_iterations):
            # 3. Assemble context pack
            context_pack: ContextPack = self.assembler.build(
                event_log=self.event_log,
                session_state=self.session,
                model_capabilities=self.adapter.capabilities,
                tools=self.tools,
            )

            # 4. Log context assembled event
            self._log_event(
                EventType.CONTEXT_ASSEMBLED,
                {
                    "turn": self.session.turn_count,
                    "iteration": iteration,
                    "message_count": len(context_pack.messages),
                    "estimated_tokens": context_pack.estimated_tokens,
                },
            )

            # 5. Call model via adapter
            try:
                if self.on_token and hasattr(self.adapter, "stream_complete"):
                    response: ModelResponse = await self.adapter.stream_complete(
                        context_pack, on_token=self.on_token
                    )
                else:
                    response = await self.adapter.complete(context_pack)
            except Exception as e:
                self._log_event(
                    EventType.ERROR,
                    {"error": str(e), "turn": self.session.turn_count, "iteration": iteration},
                )
                raise

            # 6. Log model call event and usage event
            self._log_event(
                EventType.MODEL_CALL,
                {
                    "turn": self.session.turn_count,
                    "iteration": iteration,
                    "finish_reason": response.finish_reason,
                    "has_tool_calls": bool(response.tool_calls),
                },
            )
            self._log_event(
                EventType.USAGE,
                response.usage.model_dump(),
            )

            # 7. If response has tool calls, execute them
            if response.tool_calls:
                # Store the raw tool_calls in the format LiteLLM expects
                # so the assembler can reconstruct assistant messages correctly
                raw_tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": _serialize_arguments(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ]

                # Log tool_call event (assistant message with tool calls)
                self._log_event(
                    EventType.TOOL_CALL,
                    {
                        "tool_calls": raw_tool_calls,
                        "text": response.text,
                    },
                )

                # Execute each tool call
                for tc in response.tool_calls:
                    # Notify callback
                    if self.on_tool_call:
                        self.on_tool_call(tc.name, tc.arguments)

                    # Execute tool
                    tool = self.tool_registry.get(tc.name)
                    if tool:
                        result: ToolResult = await tool.execute(**tc.arguments)
                    else:
                        result = ToolResult(
                            tool_name=tc.name,
                            output=f"Unknown tool: {tc.name}",
                            success=False,
                            error=f"Tool '{tc.name}' not found in registry",
                        )

                    # Notify callback
                    if self.on_tool_result:
                        self.on_tool_result(tc.name, result)

                    # Log tool result event
                    self._log_event(
                        EventType.TOOL_RESULT,
                        {
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "output": result.output,
                            "success": result.success,
                            "error": result.error,
                        },
                    )

                # Continue loop so model sees tool results
                continue

            # 8. If response has text and no tool calls -> done
            text = response.text or ""
            self._log_event(EventType.ASSISTANT_MESSAGE, text)
            return text

        # 9. Max iterations hit
        error_msg = f"[max iterations ({self._max_iterations}) reached]"
        self._log_event(EventType.ASSISTANT_MESSAGE, error_msg)
        return error_msg


def _serialize_arguments(arguments: dict) -> str:
    """Serialize tool call arguments to a JSON string."""
    return json.dumps(arguments)

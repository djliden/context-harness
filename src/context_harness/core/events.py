from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EventType(str, Enum):
    SESSION_START = "session_start"
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    CONTEXT_ASSEMBLED = "context_assembled"
    MODEL_CALL = "model_call"
    USAGE = "usage"
    SYSTEM_PROMPT_SET = "system_prompt_set"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ERROR = "error"


class Event(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    type: EventType
    content: Any
    metadata: dict = Field(default_factory=dict)
    session_id: str


class EventLog:
    """Append-only in-memory event store."""

    def __init__(self) -> None:
        self._events: list[Event] = []

    def append(self, event: Event) -> None:
        self._events.append(event)

    def query(
        self,
        event_type: EventType | None = None,
        since: datetime | None = None,
        limit: int | None = None,
    ) -> list[Event]:
        results = list(self._events)
        if event_type is not None:
            results = [e for e in results if e.type == event_type]
        if since is not None:
            results = [e for e in results if e.timestamp >= since]
        if limit is not None:
            results = results[:limit]
        return results

    def messages(self) -> list[Event]:
        """Return user + assistant + tool messages in order."""
        message_types = {
            EventType.USER_MESSAGE,
            EventType.ASSISTANT_MESSAGE,
            EventType.TOOL_CALL,
            EventType.TOOL_RESULT,
        }
        return [e for e in self._events if e.type in message_types]

    def to_dict(self) -> list[dict]:
        """Export all events for JSON serialization."""
        return [e.model_dump(mode="json") for e in self._events]

    def __len__(self) -> int:
        return len(self._events)

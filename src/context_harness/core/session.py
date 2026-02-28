from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field


class SessionState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex[:8]
    )
    system_prompt: str = ""
    model: str  # e.g. "gemini/gemini-3-flash-preview"
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    turn_count: int = 0

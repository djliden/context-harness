from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable

import litellm

from context_harness.adapters.base import (
    ModelCapabilities,
    ModelResponse,
    ToolCall,
    UsageRecord,
)
from context_harness.core.context import ContextPack

_logger = logging.getLogger(__name__)


class LiteLLMAdapter:
    """Wraps LiteLLM. Only place that knows about LiteLLM message/tool format."""

    def __init__(self, model: str, max_context_tokens: int = 1_000_000) -> None:
        self.model = model
        self._capabilities = ModelCapabilities(
            max_context_tokens=max_context_tokens,
            supports_tool_calling=True,
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def _build_kwargs(self, context_pack: ContextPack) -> dict:
        messages = []
        for msg in context_pack.messages:
            litellm_msg: dict = {"role": msg.role}

            if msg.content is not None:
                litellm_msg["content"] = msg.content
            elif msg.role != "assistant":
                litellm_msg["content"] = ""

            if msg.tool_calls is not None:
                litellm_msg["tool_calls"] = msg.tool_calls
                if "content" not in litellm_msg:
                    litellm_msg["content"] = None

            if msg.tool_call_id is not None:
                litellm_msg["tool_call_id"] = msg.tool_call_id

            if msg.name is not None:
                litellm_msg["name"] = msg.name

            messages.append(litellm_msg)

        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "metadata": {"mlflow.trace.session": context_pack.session_id},
        }

        if context_pack.tools:
            kwargs["tools"] = context_pack.tools

        return kwargs

    def _build_model_response(self, response: object, latency_ms: float) -> ModelResponse:
        choice = response.choices[0]
        response_message = choice.message

        text = response_message.content

        tool_calls = None
        if response_message.tool_calls:
            tool_calls = []
            for tc in response_message.tool_calls:
                arguments = tc.function.arguments
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {"raw": arguments}

                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=arguments,
                    )
                )

        usage = response.usage
        if usage is not None:
            prompt_tokens = usage.prompt_tokens or 0
            completion_tokens = usage.completion_tokens or 0
        else:
            prompt_tokens = 0
            completion_tokens = 0

        cached_tokens = 0
        if usage is not None and hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details:
            cached_tokens = getattr(
                usage.prompt_tokens_details, "cached_tokens", 0
            ) or 0

        cost = None
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception as e:
            _logger.debug("Failed to compute completion cost: %s", e)

        finish_reason = choice.finish_reason or "stop"
        if finish_reason == "tool_calls":
            pass
        elif tool_calls:
            finish_reason = "tool_calls"

        usage_record = UsageRecord(
            provider=self.model.split("/")[0] if "/" in self.model else "unknown",
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost=cost,
            latency_ms=latency_ms,
            cached_tokens=cached_tokens,
        )

        return ModelResponse(
            text=text,
            tool_calls=tool_calls,
            usage=usage_record,
            finish_reason=finish_reason,
        )

    async def complete(self, context_pack: ContextPack) -> ModelResponse:
        kwargs = self._build_kwargs(context_pack)

        start_time = time.perf_counter()
        response = await litellm.acompletion(**kwargs)
        latency_ms = (time.perf_counter() - start_time) * 1000

        return self._build_model_response(response, latency_ms)

    async def stream_complete(
        self, context_pack: ContextPack, on_token: Callable[[str], None] | None = None
    ) -> ModelResponse:
        kwargs = self._build_kwargs(context_pack)
        kwargs["stream"] = True

        start_time = time.perf_counter()
        chunks = []
        async for chunk in await litellm.acompletion(**kwargs):
            chunks.append(chunk)
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and delta.content and on_token:
                    on_token(delta.content)
        latency_ms = (time.perf_counter() - start_time) * 1000

        full_response = litellm.stream_chunk_builder(chunks)
        return self._build_model_response(full_response, latency_ms)

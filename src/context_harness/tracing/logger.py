from __future__ import annotations

import logging
from functools import wraps

_logger = logging.getLogger(__name__)

TRACE_SESSION_METADATA_KEY = "mlflow.trace.session"


class TraceLogger:
    """MLflow-based trace logger for model calls and spans."""

    def __init__(self) -> None:
        self._enabled = False
        try:
            import mlflow

            mlflow.litellm.autolog()
            self._patch_litellm_mlflow_logger()
            self._enabled = True
        except Exception as e:
            _logger.warning("MLflow tracing disabled: %s", e)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _patch_litellm_mlflow_logger(self) -> None:
        try:
            from litellm.integrations.mlflow import MlflowLogger
            from mlflow.tracing.trace_manager import InMemoryTraceManager

            if getattr(MlflowLogger, "_context_harness_session_patch", False):
                return

            original_start_span_or_trace = MlflowLogger._start_span_or_trace

            @wraps(original_start_span_or_trace)
            def _patched_start_span_or_trace(self, kwargs, start_time):
                span = original_start_span_or_trace(self, kwargs, start_time)
                try:
                    litellm_metadata = (kwargs.get("litellm_params") or {}).get("metadata") or {}
                    session_id = litellm_metadata.get(TRACE_SESSION_METADATA_KEY)
                    if session_id and hasattr(span, "request_id"):
                        InMemoryTraceManager.get_instance().set_trace_metadata(
                            span.request_id,
                            TRACE_SESSION_METADATA_KEY,
                            str(session_id),
                        )
                except Exception as e:
                    _logger.warning("Failed to stamp session metadata in MLflow callback: %s", e)
                return span

            MlflowLogger._start_span_or_trace = _patched_start_span_or_trace
            MlflowLogger._context_harness_session_patch = True
        except Exception as e:
            _logger.warning("Failed to patch LiteLLM MLflow logger: %s", e)

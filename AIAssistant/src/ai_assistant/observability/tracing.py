"""OpenTelemetry tracing and unified context managers.

The OTel tracer and the Prometheus registry are both built lazily on first use,
so importing this module never reads the process environment (ADR 0001). A
disabled or unavailable SDK yields a no-op span identical to the current API.
When ``AGENT_OBSERVABILITY=1`` *and* ``AGENT_OTLP_ENDPOINT`` points at a
collector (and the exporter package is installed) the tracer is given a
``BatchSpanProcessor`` so spans actually leave the process; if the collector is
unreachable, export is paused for a cooldown window instead of running the SDK's
multi-retry backoff loop on every batch. Every other combination records
nothing and never raises into the call path.
"""
from __future__ import annotations

import json
import logging
import re
import socket
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlparse

from ai_assistant.domain.governance import scrub_pii
from ai_assistant.settings import (
    observability_enabled,
    otel_service_name,
    otlp_exporter_endpoint,
    otlp_logs_endpoint,
    otlp_metrics_endpoint,
    trace_payloads_enabled,
)

from .langsmith_integration import (
    _active_langsmith_run,
    finish_langsmith_run,
    start_langsmith_run,
)
from .metrics import (
    HISTOGRAM_BUCKETS,
    get_metrics,
    record_latency,
    record_otel_span_outcome,
    register_process_metrics,
    set_otel_meter,
)

logger = logging.getLogger("ai_assistant.observability.tracing")

_OTLP_PROBE_TIMEOUT_SECONDS = 0.3
_OTLP_RETRY_COOLDOWN_SECONDS = 60.0
_TRACE_ATTRIBUTE_LIMIT = 16_000

_tracer_lock = threading.Lock()
# ``False`` is the "disabled" sentinel; otherwise holds the OTel Tracer (or None).
_tracer: Any = None
_tracer_provider: Any = None
_meter_provider: Any = None
_logger_provider: Any = None
_otel_log_handler: logging.Handler | None = None
_OTEL_METRIC_EXPORT_INTERVAL_MILLIS = 15_000


def _is_otlp_endpoint_reachable(
    endpoint: str,
    timeout: float = _OTLP_PROBE_TIMEOUT_SECONDS,
) -> bool:
    """Return whether the OTLP collector host:port accepts a TCP connection.

    Probing avoids calling ``OTLPSpanExporter.export`` while no collector is
    listening, which otherwise stalls per-batch on loopback TCP connection
    refusals and emits repetitive ``WARNING``/``ERROR`` retry logs.
    """
    parsed = urlparse(endpoint)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return False
    host = parsed.hostname
    if not host:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None:
        port = 443 if scheme == "https" else 80
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False
    # Prefer IPv4 before IPv6: on Windows ``localhost`` resolves ``::1`` first,
    # whereas local collectors such as Jaeger bind ``0.0.0.0:4318``.
    infos.sort(key=lambda item: item[0] != socket.AF_INET)
    for family, socktype, proto, _, sockaddr in infos:
        try:
            with socket.socket(family, socktype, proto) as sock:
                sock.settimeout(timeout)
                sock.connect(sockaddr)
                return True
        except OSError:
            continue
    return False


class _ResilientOtlpExporter:
    """Circuit-breaking SpanExporter wrapper for ``OTLPSpanExporter``."""

    def __init__(
        self,
        inner: Any,
        endpoint: str,
        *,
        failure_result: Any = None,
        cooldown_seconds: float = _OTLP_RETRY_COOLDOWN_SECONDS,
        probe_timeout: float = _OTLP_PROBE_TIMEOUT_SECONDS,
        probe: Callable[[str, float], bool] = _is_otlp_endpoint_reachable,
        clock: Callable[[], float] = time.monotonic,
        signal_name: str = "spans",
    ) -> None:
        self._inner = inner
        self._endpoint = endpoint
        self._failure_result = failure_result
        self._cooldown_seconds = cooldown_seconds
        self._probe_timeout = probe_timeout
        self._probe = probe
        self._clock = clock
        self._signal_name = signal_name
        self._verified = False
        self._retry_at = 0.0
        self._unreachable_logged = False
        self._shutdown = False

    @property
    def _preferred_temporality(self) -> Any:
        return getattr(self._inner, "_preferred_temporality", None)

    @property
    def _preferred_aggregation(self) -> Any:
        return getattr(self._inner, "_preferred_aggregation", None)

    def _trip_circuit(self) -> None:
        self._verified = False
        self._retry_at = self._clock() + self._cooldown_seconds
        self._unreachable_logged = True

    def _ensure_collector_ready(self) -> bool:
        if self._verified:
            return True
        if self._clock() < self._retry_at:
            return False
        if not self._probe(self._endpoint, self._probe_timeout):
            self._retry_at = self._clock() + self._cooldown_seconds
            if not self._unreachable_logged:
                logger.info(
                    "OTLP collector unreachable at %s — %s stay in-process",
                    self._endpoint,
                    self._signal_name,
                )
                self._unreachable_logged = True
            return False
        self._verified = True
        if self._unreachable_logged:
            logger.info(
                "OTLP collector reachable at %s — resuming %s export",
                self._endpoint,
                self._signal_name,
            )
            self._unreachable_logged = False
        return True

    def export(self, batch: Sequence[Any], *args: Any, **kwargs: Any) -> Any:
        if self._shutdown or not self._ensure_collector_ready():
            return self._failure_result
        try:
            result = self._inner.export(batch, *args, **kwargs)
        except Exception as exc:
            logger.info("OTLP %s export failed (%s) — pausing export", self._signal_name, exc)
            self._trip_circuit()
            return self._failure_result
        if self._failure_result is not None and result == self._failure_result:
            self._trip_circuit()
        return result

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        if self._shutdown:
            return False
        if not self._verified and self._clock() < self._retry_at:
            return True
        return bool(self._inner.force_flush(timeout_millis))

    def shutdown(self, *args: Any, **kwargs: Any) -> None:
        self._shutdown = True
        self._inner.shutdown(*args, **kwargs)


def _build_otel_resource() -> Any | None:
    """Build the OTel ``Resource`` carrying ``service.name``, or ``None``."""
    try:
        from opentelemetry.sdk.resources import Resource
    except ImportError:
        return None
    return Resource.create({"service.name": otel_service_name()})


def _build_provider(provider_cls: Any, resource: Any | None, **extra: Any) -> Any:
    """Instantiate an OTel provider with ``resource`` when available."""
    if resource is None:
        return provider_cls(**extra)
    return provider_cls(resource=resource, **extra)


def _build_tracer() -> Any:
    """Resolve the tracer, wiring the OTLP exporter when one is configured."""
    global _tracer_provider
    from opentelemetry import trace

    endpoint = otlp_exporter_endpoint()
    if endpoint:
        try:
            import opentelemetry.sdk.trace.export as trace_export
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace import TracerProvider
        except ImportError:
            logger.warning(
                "AGENT_OTLP_ENDPOINT is set but opentelemetry-exporter-otlp is "
                "not installed — spans stay in-process"
            )
        else:
            failure_result = getattr(
                getattr(trace_export, "SpanExportResult", None),
                "FAILURE",
                None,
            )
            exporter = _ResilientOtlpExporter(
                OTLPSpanExporter(endpoint=endpoint),
                endpoint,
                failure_result=failure_result,
                signal_name="spans",
            )
            provider = _build_provider(TracerProvider, _build_otel_resource())
            batch_processor_cls: Any = trace_export.BatchSpanProcessor
            provider.add_span_processor(batch_processor_cls(exporter))
            trace.set_tracer_provider(provider)
            _tracer_provider = provider
            logger.info("OTLP span export enabled -> %s", endpoint)
    return trace.get_tracer("3d-reconstruction.agent")


def _build_histogram_views() -> list[Any]:
    """Build explicit second-based histogram views for the OTel MeterProvider."""
    try:
        from opentelemetry.metrics import Histogram
        from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
    except ImportError:
        return []
    return [
        View(
            instrument_type=Histogram,
            instrument_name=name,
            aggregation=ExplicitBucketHistogramAggregation(boundaries=list(boundaries)),
        )
        for name, boundaries in HISTOGRAM_BUCKETS.items()
    ]


def configure_otlp_metrics() -> bool:
    """Wire OTLP metrics export to the Collector when enabled and configured."""
    global _meter_provider
    endpoint = otlp_metrics_endpoint()
    if not endpoint:
        return False
    if _meter_provider is not None:
        return True
    try:
        import opentelemetry.sdk.metrics.export as metrics_export
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.sdk.metrics import MeterProvider
    except ImportError:
        logger.warning(
            "OTLP metrics endpoint is set but opentelemetry-exporter-otlp is "
            "not installed — metrics stay local"
        )
        return False
    failure_result = getattr(
        getattr(metrics_export, "MetricExportResult", None),
        "FAILURE",
        None,
    )
    exporter = _ResilientOtlpExporter(
        OTLPMetricExporter(endpoint=endpoint),
        endpoint,
        failure_result=failure_result,
        signal_name="metrics",
    )
    reader = metrics_export.PeriodicExportingMetricReader(
        exporter,  # type: ignore[arg-type]
        export_interval_millis=_OTEL_METRIC_EXPORT_INTERVAL_MILLIS,
    )
    views = _build_histogram_views()
    provider_kwargs: dict[str, Any] = {"metric_readers": [reader]}
    if views:
        provider_kwargs["views"] = views
    provider = _build_provider(
        MeterProvider,
        _build_otel_resource(),
        **provider_kwargs,
    )
    _meter_provider = provider
    meter = provider.get_meter("3d-reconstruction.agent")
    set_otel_meter(meter)
    register_process_metrics(meter)
    logger.info("OTLP metrics export enabled -> %s", endpoint)
    return True


def configure_otlp_logging(root_logger: logging.Logger | None = None) -> bool:
    """Wire OTLP log export to the Collector (routed to Loki) when configured."""
    global _logger_provider, _otel_log_handler
    endpoint = otlp_logs_endpoint()
    if not endpoint:
        return False
    if _logger_provider is not None:
        return True
    try:
        import opentelemetry.sdk._logs.export as logs_export
        from opentelemetry.exporter.otlp.proto.http._log_exporter import (
            OTLPLogExporter,
        )
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
    except ImportError:
        logger.warning(
            "OTLP logs endpoint is set but opentelemetry-exporter-otlp is "
            "not installed — logs stay local"
        )
        return False
    failure_result = getattr(
        getattr(logs_export, "LogRecordExportResult", None),
        "FAILURE",
        None,
    )
    exporter = _ResilientOtlpExporter(
        OTLPLogExporter(endpoint=endpoint),
        endpoint,
        failure_result=failure_result,
        signal_name="logs",
    )
    provider = _build_provider(LoggerProvider, _build_otel_resource())
    provider.add_log_record_processor(logs_export.BatchLogRecordProcessor(exporter))  # type: ignore[arg-type]
    handler = LoggingHandler(level=logging.INFO, logger_provider=provider)
    target_logger = logging.getLogger() if root_logger is None else root_logger
    target_logger.addHandler(handler)
    _logger_provider = provider
    _otel_log_handler = handler
    logger.info("OTLP log export enabled -> %s", endpoint)
    return True


def _shutdown_provider(provider: Any, label: str) -> None:
    if provider is None:
        return
    try:
        provider.shutdown()
    except Exception as exc:
        logger.warning("Shutting down OTel %s provider failed: %s", label, exc)


def shutdown_observability(root_logger: logging.Logger | None = None) -> None:
    """Flush and shut down OTel trace/metric/log providers and detach handler."""
    global _tracer, _tracer_provider, _meter_provider, _logger_provider, _otel_log_handler
    if _otel_log_handler is not None:
        target_logger = logging.getLogger() if root_logger is None else root_logger
        target_logger.removeHandler(_otel_log_handler)
        _otel_log_handler.close()
        _otel_log_handler = None
    set_otel_meter(None)
    _shutdown_provider(_logger_provider, "log")
    _shutdown_provider(_meter_provider, "metric")
    _shutdown_provider(_tracer_provider, "trace")
    _logger_provider = None
    _meter_provider = None
    _tracer_provider = None
    _tracer = None


def _get_tracer() -> Any:
    """Return the cached OTel tracer, or ``None`` when observability is off."""
    global _tracer
    if _tracer is None:
        with _tracer_lock:
            if _tracer is None:
                _tracer = False
                if observability_enabled():
                    try:
                        _tracer = _build_tracer()
                    except ImportError:
                        _tracer = False
    return _tracer


def _trace_payload_text(payload: dict[str, Any]) -> tuple[str, bool]:
    """Return a bounded, PII-scrubbed JSON preview suitable for one OTel attribute."""
    try:
        encoded = json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        encoded = repr(payload)
    encoded = scrub_pii(encoded)
    truncated = len(encoded) > _TRACE_ATTRIBUTE_LIMIT
    if truncated:
        encoded = encoded[:_TRACE_ATTRIBUTE_LIMIT] + "... [truncated]"
    return encoded, truncated


def _set_trace_payload_attributes(
    trace_span: Any,
    namespace: str,
    payload: dict[str, Any],
) -> None:
    """Attach a readable, scrubbed payload plus scalar fields to an OTel span."""
    if trace_span is None or not hasattr(trace_span, "set_attribute"):
        return
    if not trace_payloads_enabled():
        return
    encoded, truncated = _trace_payload_text(payload)
    trace_span.set_attribute(f"{namespace}.json", encoded)
    trace_span.set_attribute(f"{namespace}.truncated", truncated)
    for key, value in payload.items():
        if isinstance(value, str):
            trace_span.set_attribute(f"{namespace}.{key}", scrub_pii(value))
        elif isinstance(value, (bool, int, float)):
            trace_span.set_attribute(f"{namespace}.{key}", value)


def _mark_span_error_if_needed(
    trace_span: Any,
    outcome: str,
    run_outputs: dict[str, Any],
) -> None:
    """Flag the OTel span as ERROR on raised exceptions or dict-shaped errors."""
    if trace_span is None or not hasattr(trace_span, "set_status"):
        return
    is_error = (
        outcome == "error"
        or run_outputs.get("success") is False
        or "error" in run_outputs
    )
    if not is_error:
        return
    try:
        from opentelemetry.trace import Status, StatusCode
    except ImportError:
        return
    reason = str(run_outputs.get("error") or ("error" if outcome == "success" else outcome))
    trace_span.set_status(Status(StatusCode.ERROR, scrub_pii(reason)[:256]))


@contextmanager
def span(
    name: str,
    *,
    trace_inputs: dict[str, Any] | None = None,
    trace_metadata: dict[str, Any] | None = None,
    run_type: str = "chain",
    **attributes: Any,
) -> Iterator[dict[str, Any] | None]:
    """Emit one unified OpenTelemetry span and LangSmith run.

    Existing callers that only pass attributes retain the original no-value
    context-manager API. A caller that supplies ``trace_inputs`` receives a
    context whose ``outputs`` mapping is exported to both backends, allowing a
    logical operation to produce one run instead of an OTel/LangSmith pair of
    duplicate nested runs.
    """
    started = time.monotonic()
    tracer = _get_tracer()
    trace_cm = tracer.start_as_current_span(name) if tracer else None
    trace_span = None
    if trace_cm:
        trace_span = trace_cm.__enter__()
        for key, value in attributes.items():
            if value is not None and hasattr(trace_span, "set_attribute"):
                trace_span.set_attribute(key, value)
        if trace_inputs is not None:
            _set_trace_payload_attributes(trace_span, "agent.node.input", trace_inputs)
        if trace_metadata is not None:
            _set_trace_payload_attributes(trace_span, "agent.node.metadata", trace_metadata)

    langsmith_inputs = trace_inputs if trace_inputs is not None else {"attributes": attributes}
    langsmith_metadata = trace_metadata if trace_metadata is not None else attributes
    run_id = start_langsmith_run(name, run_type, langsmith_inputs, langsmith_metadata)
    token = _active_langsmith_run.set(run_id) if run_id else None
    context: dict[str, Any] = {"run_id": run_id, "outputs": {}}
    error: Exception | None = None
    outcome = "error"
    try:
        yield context if trace_inputs is not None else None
        outcome = "success"
    except Exception as exc:
        error = exc
        raise
    finally:
        elapsed = time.monotonic() - started
        record_latency(name, elapsed)
        metrics = get_metrics()
        if metrics:
            metrics["requests"].labels(name, outcome).inc()
            metrics["latency"].labels(name).observe(elapsed)
        record_otel_span_outcome(name, outcome, elapsed)
        outputs = context.get("outputs", {})
        if not isinstance(outputs, dict):
            outputs = {"value": outputs}
        run_outputs = dict(outputs)
        run_outputs["outcome"] = outcome
        run_outputs.setdefault("duration_ms", round(elapsed * 1000))
        if trace_span is not None and trace_inputs is not None:
            _set_trace_payload_attributes(trace_span, "agent.node.output", run_outputs)
        _mark_span_error_if_needed(trace_span, outcome, run_outputs)
        if trace_cm:
            trace_cm.__exit__(type(error) if error else None, error,
                              error.__traceback__ if error else None)
        if run_id:
            finish_langsmith_run(run_id, run_outputs, error)
        if token is not None:
            _active_langsmith_run.reset(token)


@contextmanager
def langsmith_trace(name: str, run_type: str = "chain",
                    inputs: dict[str, Any] | None = None,
                    metadata: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Trace a logical agent run and yield a dict for its output payload.

    A disabled or unavailable SDK yields the same no-op context, so callers
    do not need environment checks and the existing OTel/file logging path is
    unaffected.
    """
    context: dict[str, Any] = {"run_id": None, "outputs": {}}
    run_id = start_langsmith_run(name, run_type, inputs or {}, metadata)
    if run_id is None:
        yield context
        return

    context["run_id"] = run_id
    token = _active_langsmith_run.set(run_id)
    error: Exception | None = None
    try:
        yield context
    except Exception as exc:
        error = exc
        raise
    finally:
        finish_langsmith_run(run_id, context.get("outputs", {}), error)
        _active_langsmith_run.reset(token)


def current_traceparent() -> str | None:
    """The W3C ``traceparent`` for the active span, or ``None`` outside one.

    Lets an outbound call (the A2A client) carry the trace across the process
    boundary so a remote agent's spans can join the same trace. With no OTel
    SDK importable, observability off, or no active span there is nothing
    valid to propagate — ``None`` is returned rather than a fabricated id, so
    the caller omits the header instead of starting a bogus trace.
    """
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    context = trace.get_current_span().get_span_context()
    if not context.is_valid:
        return None
    trace_flags = getattr(context, "trace_flags", 0)
    return f"00-{context.trace_id:032x}-{context.span_id:016x}-{trace_flags:02x}"


_TRACEPARENT_PATTERN = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


def _parse_traceparent(header: str | None) -> tuple[int, int, int] | None:
    """Parse a W3C ``traceparent`` into ``(trace_id, span_id, flags)``.

    Only the version this service emits (``00``) is accepted; all-zero ids are
    rejected because the spec marks them invalid. Anything else — absent,
    malformed, a future version — returns ``None`` so the caller treats the
    header as absent rather than guessing.
    """
    if not header:
        return None
    match = _TRACEPARENT_PATTERN.match(header.strip())
    if match is None:
        return None
    trace_id = int(match.group(1), 16)
    span_id = int(match.group(2), 16)
    if trace_id == 0 or span_id == 0:
        return None
    return trace_id, span_id, int(match.group(3), 16)


@contextmanager
def attach_inbound_traceparent(header: str | None) -> Iterator[None]:
    """Join the caller's trace for one inbound request.

    ``current_traceparent`` is the outbound half — the A2A client attaching
    the header on the way out. This is the inbound half: a valid W3C
    ``traceparent`` becomes a remote, non-recording parent span attached to
    the OTel context, so every span created inside the block — including the
    A2A worker thread's, which inherits the context through the
    ``contextvars`` snapshot in ``application.tasks.TaskService`` — joins the
    caller's trace instead of starting a new root.

    A missing header, a malformed one, or an SDK that is not importable all
    yield a no-op context: propagation may fail, the request may not.
    """
    parsed = _parse_traceparent(header)
    if parsed is None:
        yield
        return
    try:
        from opentelemetry import context as otel_context
        from opentelemetry.trace import (
            NonRecordingSpan,
            SpanContext,
            TraceFlags,
            set_span_in_context,
        )
    except ImportError:
        yield
        return
    trace_id, span_id, flags = parsed
    parent = set_span_in_context(
        NonRecordingSpan(
            SpanContext(trace_id=trace_id, span_id=span_id,
                        is_remote=True, trace_flags=TraceFlags(flags))
        )
    )
    token = otel_context.attach(parent)
    try:
        yield
    finally:
        otel_context.detach(token)

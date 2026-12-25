"""Prometheus metrics for agent observability.

Enabled only if ``AGENT_OBSERVABILITY=1`` is set. The flag is parsed through
``settings`` on first use, so importing this module never reads the process
environment (ADR 0001).
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from ai_assistant.exec_policy import resolve_tool_binary
from ai_assistant.settings import observability_enabled

_metrics: dict[str, Any] | None = None
_otel_metrics: dict[str, Any] = {}
_PROCESS_STARTED = time.monotonic()

_GPU_CACHE_TTL_SECONDS = 15.0
_GPU_QUERY_TIMEOUT_SECONDS = 2.0
_MIB_TO_BYTES = 1024 * 1024
_gpu_cache: tuple[float, list[dict[str, Any]]] | None = None

_STORAGE_STORE_FILES: dict[str, tuple[str, ...]] = {
    "checkpoints": ("checkpoints.sqlite", "checkpoints.sqlite-wal", "checkpoints.sqlite-shm"),
    "memory": ("memory.sqlite", "memory.sqlite-wal", "memory.sqlite-shm"),
    "tasks": ("tasks.sqlite", "tasks.sqlite-wal", "tasks.sqlite-shm"),
    "rag_cache": ("faiss_index.bin", "chunks.pkl", "bm25.pkl", "metadata.json"),
}

#: Explicit second-based histogram boundaries shared by Prometheus and OTel
#: views. OpenTelemetry's SDK defaults target milliseconds (0..10000), which
#: collapses sub-5s latencies into one bucket when recording seconds.
#: Upper bounds reach 300s because multi-step agentic/LLM requests routinely
#: exceed 60s on local hardware.
_SECONDS_HISTOGRAM_BUCKETS: tuple[float, ...] = (
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 180.0, 300.0,
)
_HTTP_LATENCY_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 180.0, 300.0,
)
_TTFT_BUCKETS: tuple[float, ...] = (
    0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0,
)

#: Maps OpenTelemetry histogram instrument names to second-based boundaries.
HISTOGRAM_BUCKETS: dict[str, tuple[float, ...]] = {
    "agent_request_duration": _SECONDS_HISTOGRAM_BUCKETS,
    "agent_tool_duration": _SECONDS_HISTOGRAM_BUCKETS,
    "agent_recovery": _SECONDS_HISTOGRAM_BUCKETS,
    "agent_http_request_duration": _HTTP_LATENCY_BUCKETS,
    "agent_llm_request_duration": _SECONDS_HISTOGRAM_BUCKETS,
    "agent_llm_ttft": _TTFT_BUCKETS,
}

#: Per-node samples retained for in-process quantiles (SCORECARD #2). Bounded
#: so a long-lived process cannot grow this without limit.
_LATENCY_WINDOW = 512
_latency_samples: dict[str, deque[float]] = {}


def set_otel_meter(meter: Any | None) -> None:
    """Install (or clear) the OpenTelemetry meter mirroring Prometheus metrics."""
    global _otel_metrics
    if meter is None:
        _otel_metrics = {}
        return
    _otel_metrics = {
        "requests": meter.create_counter("agent_requests", unit="1", description="Agent requests"),
        "http_requests": meter.create_counter("agent_http_requests", unit="1", description="HTTP responses"),
        "http_latency": meter.create_histogram(
            "agent_http_request_duration", unit="s", description="HTTP request latency",
        ),
        "http_in_flight": meter.create_up_down_counter(
            "agent_http_in_flight_requests", unit="1", description="In-flight HTTP requests",
        ),
        "latency": meter.create_histogram("agent_request_duration", unit="s", description="Agent request latency"),
        "tool": meter.create_counter("agent_tool_calls", unit="1", description="Tool calls"),
        "tool_latency": meter.create_histogram("agent_tool_duration", unit="s", description="Tool duration"),
        "tokens": meter.create_counter("agent_tokens", unit="1", description="Tokens used"),
        "llm_requests": meter.create_counter("agent_llm_requests", unit="1", description="LLM completion calls"),
        "llm_latency": meter.create_histogram(
            "agent_llm_request_duration", unit="s", description="LLM completion duration",
        ),
        "llm_ttft": meter.create_histogram(
            "agent_llm_ttft", unit="s", description="LLM time to first visible token",
        ),
        "approval": meter.create_counter("agent_approval_decisions", unit="1", description="Approval decisions"),
        "schema": meter.create_counter("agent_schema_errors", unit="1", description="Rejected tool schemas"),
        "guard": meter.create_counter(
            "agent_step_action_guard", unit="1", description="Plan-step/action guard decisions",
        ),
        "recovery": meter.create_histogram(
            "agent_recovery", unit="s", description="Time from cancel request to stop",
        ),
        "throttle": meter.create_counter(
            "agent_http_throttled", unit="1", description="Requests refused by admission governor",
        ),
    }


def _default_storage_paths() -> tuple[Path | None, Path | None]:
    """Resolve ``(data_dir, cache_dir)`` lazily without widening imports."""
    try:
        from ai_assistant.config.paths import get_paths

        paths = get_paths()
    except OSError:
        return None, None
    return paths.data_dir, paths.cache_dir


def _file_group_bytes(cache_dir: Path, filenames: tuple[str, ...]) -> int:
    total = 0
    for name in filenames:
        candidate = cache_dir / name
        try:
            total += candidate.stat().st_size
        except OSError:
            continue
    return total


def _parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_nvidia_smi_line(line: str) -> dict[str, Any] | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 7:
        return None
    mem_used = _parse_optional_float(parts[2])
    mem_total = _parse_optional_float(parts[3])
    gpu_util = _parse_optional_float(parts[4])
    return {
        "gpu": parts[0],
        "name": parts[1],
        "memory_used_bytes": mem_used * _MIB_TO_BYTES if mem_used is not None else None,
        "memory_total_bytes": mem_total * _MIB_TO_BYTES if mem_total is not None else None,
        "utilization_ratio": gpu_util / 100.0 if gpu_util is not None else None,
        "temperature_celsius": _parse_optional_float(parts[5]),
        "power_watts": _parse_optional_float(parts[6]),
    }


def _probe_nvidia_gpus(now: float | None = None) -> list[dict[str, Any]]:
    """Query NVIDIA GPUs via ``nvidia-smi`` with a short TTL cache."""
    global _gpu_cache
    current = time.monotonic() if now is None else now
    if _gpu_cache is not None and current - _gpu_cache[0] < _GPU_CACHE_TTL_SECONDS:
        return _gpu_cache[1]
    exe = resolve_tool_binary("nvidia-smi")
    if not exe:
        _gpu_cache = (current, [])
        return []
    try:
        extra_kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            extra_kwargs["creationflags"] = 0x08000000
        completed = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=_GPU_QUERY_TIMEOUT_SECONDS,
            **extra_kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        _gpu_cache = (current, [])
        return []
    if completed.returncode != 0:
        _gpu_cache = (current, [])
        return []
    parsed: list[dict[str, Any]] = []
    for raw_line in completed.stdout.splitlines():
        row = _parse_nvidia_smi_line(raw_line)
        if row is not None:
            parsed.append(row)
    _gpu_cache = (current, parsed)
    return parsed


def _gpu_observations(observation_cls: Any, field: str) -> list[Any]:
    rows = _probe_nvidia_gpus()
    results: list[Any] = []
    for row in rows:
        value = row.get(field)
        if value is not None:
            results.append(observation_cls(value, {"gpu": row["gpu"], "name": row["name"]}))
    return results


def _register_gpu_metrics(meter: Any, observation_cls: Any) -> None:
    """Attach observable GPU/VRAM gauges backed by cached ``nvidia-smi``."""
    specs = (
        ("agent_gpu_memory_used", "memory_used_bytes", "By", "GPU memory used in bytes"),
        ("agent_gpu_memory_total", "memory_total_bytes", "By", "GPU memory total in bytes"),
        ("agent_gpu_utilization_ratio", "utilization_ratio", "1", "GPU compute utilization ratio (0..1)"),
        ("agent_gpu_temperature", "temperature_celsius", "Cel", "GPU temperature in Celsius"),
        ("agent_gpu_power", "power_watts", "W", "GPU power draw in watts"),
    )
    for name, field, unit, desc in specs:
        meter.create_observable_gauge(
            name,
            callbacks=[lambda _opts, f=field: _gpu_observations(observation_cls, f)],
            unit=unit,
            description=desc,
        )


def _disk_usage_observations(observation_cls: Any, target_dir: Path, field: str) -> list[Any]:
    try:
        usage = shutil.disk_usage(target_dir)
    except OSError:
        return []
    return [observation_cls(getattr(usage, field), {"target": "data"})]


def _storage_file_observations(observation_cls: Any, cache_dir: Path) -> list[Any]:
    return [
        observation_cls(_file_group_bytes(cache_dir, files), {"store": store})
        for store, files in _STORAGE_STORE_FILES.items()
    ]


def _register_disk_metrics(
    meter: Any,
    observation_cls: Any,
    *,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    psutil_module: Any | None = None,
) -> None:
    """Attach observable disk space, SQLite/RAG store size, and I/O gauges."""
    default_data, default_cache = (None, None)
    if data_dir is None or cache_dir is None:
        default_data, default_cache = _default_storage_paths()
    resolved_data = data_dir if data_dir is not None else default_data
    resolved_cache = cache_dir if cache_dir is not None else default_cache

    if resolved_data is not None:
        for name, field, desc in (
            ("agent_disk_total", "total", "Total disk capacity for application data in bytes"),
            ("agent_disk_used", "used", "Used disk space for application data in bytes"),
            ("agent_disk_free", "free", "Available disk space for application data in bytes"),
        ):
            meter.create_observable_gauge(
                name,
                callbacks=[lambda _opts, p=resolved_data, f=field: _disk_usage_observations(observation_cls, p, f)],
                unit="By",
                description=desc,
            )

    if resolved_cache is not None:
        meter.create_observable_gauge(
            "agent_storage_file",
            callbacks=[lambda _opts, p=resolved_cache: _storage_file_observations(observation_cls, p)],
            unit="By",
            description="Persisted SQLite and RAG cache file sizes in bytes",
        )

    if psutil_module is not None:
        def _observe_disk_io(field: str) -> list[Any]:
            counters = psutil_module.disk_io_counters()
            if counters is None:
                return []
            return [observation_cls(getattr(counters, field))]

        meter.create_observable_counter(
            "agent_disk_read",
            callbacks=[lambda _opts: _observe_disk_io("read_bytes")],
            unit="By",
            description="Host disk bytes read",
        )
        meter.create_observable_counter(
            "agent_disk_write",
            callbacks=[lambda _opts: _observe_disk_io("write_bytes")],
            unit="By",
            description="Host disk bytes written",
        )


def _open_descriptor_count(proc: Any) -> int | None:
    num_fds = getattr(proc, "num_fds", None)
    if callable(num_fds):
        return int(num_fds())
    num_handles = getattr(proc, "num_handles", None)
    if callable(num_handles):
        return int(num_handles())
    return None


def register_process_metrics(
    meter: Any,
    *,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> None:
    """Attach observable runtime, disk, storage, and GPU gauges to an OTel meter."""
    try:
        from opentelemetry.metrics import Observation
    except ImportError:
        return

    meter.create_observable_gauge(
        "agent_process_uptime",
        callbacks=[lambda _opts: [Observation(max(0.0, time.monotonic() - _PROCESS_STARTED))]],
        unit="s",
        description="Process uptime in seconds",
    )
    _register_gpu_metrics(meter, Observation)
    psutil_module: Any | None = None
    try:
        import psutil

        psutil_module = psutil
    except ImportError:
        pass
    _register_disk_metrics(
        meter,
        Observation,
        data_dir=data_dir,
        cache_dir=cache_dir,
        psutil_module=psutil_module,
    )
    if psutil_module is None:
        return
    proc = psutil_module.Process()

    def _observe_rss(_opts: Any) -> list[Observation]:
        return [Observation(proc.memory_info().rss)]

    def _observe_cpu(_opts: Any) -> list[Observation]:
        times = proc.cpu_times()
        return [Observation(times.user + times.system)]

    def _observe_threads(_opts: Any) -> list[Observation]:
        return [Observation(proc.num_threads())]

    def _observe_fds(_opts: Any) -> list[Observation]:
        count = _open_descriptor_count(proc)
        return [] if count is None else [Observation(count)]

    meter.create_observable_gauge(
        "agent_process_resident_memory",
        callbacks=[_observe_rss],
        unit="By",
        description="Process resident set size in bytes",
    )
    meter.create_observable_counter(
        "agent_process_cpu",
        callbacks=[_observe_cpu],
        unit="s",
        description="Process CPU time (user + system) in seconds",
    )
    meter.create_observable_gauge(
        "agent_process_threads",
        callbacks=[_observe_threads],
        unit="",
        description="Active OS threads in the AI Assistant process",
    )
    meter.create_observable_gauge(
        "agent_process_open_fds",
        callbacks=[_observe_fds],
        unit="",
        description="Open file descriptors (POSIX) or handles (Windows)",
    )


def _otel_add(key: str, amount: float | int, attributes: dict[str, str] | None = None) -> None:
    instrument = _otel_metrics.get(key)
    if instrument is not None:
        if attributes is None:
            instrument.add(amount)
        else:
            instrument.add(amount, attributes)


def _otel_record(key: str, value: float, attributes: dict[str, str] | None = None) -> None:
    instrument = _otel_metrics.get(key)
    if instrument is not None:
        if attributes is None:
            instrument.record(value)
        else:
            instrument.record(value, attributes)


def record_otel_span_outcome(name: str, outcome: str, elapsed: float) -> None:
    """Mirror one span outcome/latency to OpenTelemetry metrics when enabled."""
    _otel_add("requests", 1, {"endpoint": name, "status": outcome})
    _otel_record("latency", max(0.0, elapsed), {"endpoint": name})


def get_metrics() -> dict[str, Any]:
    """Lazily build the Prometheus registry, or an empty dict when disabled."""
    global _metrics
    if _metrics is None:
        _metrics = {}
        if observability_enabled():
            try:
                from prometheus_client import Counter, Gauge, Histogram

                _metrics = {
                    "requests": Counter("agent_requests_total", "Agent requests", ["endpoint", "status"]),
                    "http_requests": Counter(
                        "agent_http_requests_total",
                        "HTTP responses",
                        ["method", "status", "route"],
                    ),
                    "http_latency": Histogram(
                        "agent_http_request_duration_seconds",
                        "HTTP request latency",
                        ["method", "route"],
                        buckets=_HTTP_LATENCY_BUCKETS,
                    ),
                    "http_in_flight": Gauge(
                        "agent_http_in_flight_requests",
                        "In-flight HTTP requests",
                    ),
                    "latency": Histogram(
                        "agent_request_duration_seconds",
                        "Agent request latency",
                        ["endpoint"],
                        buckets=_SECONDS_HISTOGRAM_BUCKETS,
                    ),
                    "tool": Counter("agent_tool_calls_total", "Tool calls", ["tool", "outcome"]),
                    "tool_latency": Histogram(
                        "agent_tool_duration_seconds",
                        "Tool duration",
                        ["tool"],
                        buckets=_SECONDS_HISTOGRAM_BUCKETS,
                    ),
                    "tokens": Counter("agent_tokens_total", "Tokens used", ["type"]),
                    "llm_requests": Counter(
                        "agent_llm_requests_total",
                        "LLM completion calls",
                        ["mode", "outcome"],
                    ),
                    "llm_latency": Histogram(
                        "agent_llm_request_duration_seconds",
                        "LLM completion duration",
                        ["mode"],
                        buckets=_SECONDS_HISTOGRAM_BUCKETS,
                    ),
                    "llm_ttft": Histogram(
                        "agent_llm_ttft_seconds",
                        "LLM time to first visible token",
                        ["mode"],
                        buckets=_TTFT_BUCKETS,
                    ),
                    "approval": Counter("agent_approval_decisions_total", "Approval decisions", ["outcome"]),
                    "schema": Counter("agent_schema_errors_total", "Rejected tool schemas", ["tool"]),
                    "guard": Counter("agent_step_action_guard_total", "Plan-step/action guard decisions", ["outcome"]),
                    "recovery": Histogram(
                        "agent_recovery_seconds",
                        "Time from the cancel request to the runner actually stopping",
                        buckets=_SECONDS_HISTOGRAM_BUCKETS,
                    ),
                    "throttle": Counter(
                        "agent_http_throttled_total",
                        "Requests refused by the admission governor",
                        ["surface"],
                    ),
                }
            except ImportError:
                _metrics = {}
    return _metrics


def record_tool(tool: str, success: bool, duration_seconds: float | None = None) -> None:
    outcome = "success" if success else "error"
    metrics = get_metrics()
    if metrics:
        metrics["tool"].labels(tool, outcome).inc()
        if duration_seconds is not None:
            metrics["tool_latency"].labels(tool).observe(max(0.0, duration_seconds))
    _otel_add("tool", 1, {"tool": tool, "outcome": outcome})
    if duration_seconds is not None:
        _otel_record("tool_latency", max(0.0, duration_seconds), {"tool": tool})


def record_http_request(method: str, status_code: int, route: str = "unknown") -> None:
    """Record the actual HTTP response code with bounded-cardinality labels."""
    method_upper = method.upper()
    metrics = get_metrics()
    if metrics:
        metrics["http_requests"].labels(method_upper, str(status_code), route).inc()
    _otel_add("http_requests", 1, {"method": method_upper, "status": str(status_code), "route": route})


def record_http_duration(method: str, route: str, duration_seconds: float) -> None:
    """Record HTTP latency keyed by method and bounded route template."""
    safe_seconds = max(0.0, duration_seconds)
    method_upper = method.upper()
    metrics = get_metrics()
    if metrics:
        metrics["http_latency"].labels(method_upper, route).observe(safe_seconds)
    _otel_record("http_latency", safe_seconds, {"method": method_upper, "route": route})


def track_http_in_flight(delta: int) -> None:
    """Adjust the in-flight HTTP request gauge (+1 on entry, -1 on exit)."""
    metrics = get_metrics()
    if metrics:
        if delta >= 0:
            metrics["http_in_flight"].inc(delta)
        else:
            metrics["http_in_flight"].dec(-delta)
    _otel_add("http_in_flight", delta)


def record_llm_request(mode: str, success: bool, duration_seconds: float) -> None:
    """Record one LLM completion call outcome and latency by mode."""
    outcome = "success" if success else "error"
    safe_seconds = max(0.0, duration_seconds)
    metrics = get_metrics()
    if metrics:
        metrics["llm_requests"].labels(mode, outcome).inc()
        metrics["llm_latency"].labels(mode).observe(safe_seconds)
    _otel_add("llm_requests", 1, {"mode": mode, "outcome": outcome})
    _otel_record("llm_latency", safe_seconds, {"mode": mode})


def record_llm_ttft(mode: str, seconds: float) -> None:
    """Record time to first visible token for a streaming LLM response."""
    safe_seconds = max(0.0, seconds)
    metrics = get_metrics()
    if metrics:
        metrics["llm_ttft"].labels(mode).observe(safe_seconds)
    _otel_record("llm_ttft", safe_seconds, {"mode": mode})


def record_approval(outcome: str) -> None:
    """Record an approval decision (approved, rejected, expired or missing)."""
    metrics = get_metrics()
    if metrics:
        metrics["approval"].labels(outcome).inc()
    _otel_add("approval", 1, {"outcome": outcome})


def record_schema_error(tool: str) -> None:
    metrics = get_metrics()
    if metrics:
        metrics["schema"].labels(tool).inc()
    _otel_add("schema", 1, {"tool": tool})


def record_recovery(seconds: float) -> None:
    """Report cancel-to-stop latency — SCORECARD metric #4."""
    safe_seconds = max(0.0, seconds)
    metrics = get_metrics()
    if metrics:
        metrics["recovery"].observe(safe_seconds)
    _otel_record("recovery", safe_seconds)


def record_latency(name: str, seconds: float) -> None:
    """Track a bounded window of raw latency samples per node.

    Prometheus histograms answer quantiles only at query time (PromQL
    ``histogram_quantile``), but SCORECARD metric #2 wants a *measured* p95
    without a round-trip, so the most recent ``_LATENCY_WINDOW`` samples per
    node are kept in-process. Gated behind observability like every other
    recorder — a process with observability off measures nothing.
    """
    metrics = get_metrics()
    if metrics:
        _latency_samples.setdefault(name, deque(maxlen=_LATENCY_WINDOW)).append(
            max(0.0, seconds)
        )


def _p95_of(samples: deque[float]) -> float:
    """p95 of a non-empty sample window (nearest-rank)."""
    ordered = sorted(samples)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def p95_latency_seconds(name: str) -> float | None:
    """p95 of the retained window for one node, or ``None`` when it has none."""
    samples = _latency_samples.get(name)
    if not samples:
        return None
    return _p95_of(samples)


def p95_latency_by_node(prefix: str = "agent.") -> dict[str, float]:
    """Measured p95 per timed node, keyed without the span prefix.

    ``span()`` names graph nodes ``agent.<node>``; this returns ``{node: p95}``
    for the nodes that actually carry a timed span (``plan``, ``reason``,
    ``tool``, ``reflect``). ``approval`` is a decision counter, not a timed
    span, so it never appears here — measuring it would report human response
    time rather than system latency. Every entry in ``_latency_samples`` is
    non-empty by construction (``record_latency`` appends what it creates), so
    no emptiness guard is needed here.
    """
    return {
        name.removeprefix(prefix): _p95_of(samples)
        for name, samples in sorted(_latency_samples.items())
        if name.startswith(prefix)
    }


def prometheus_payload() -> bytes | None:
    metrics = get_metrics()
    if not metrics:
        return None
    from prometheus_client import generate_latest
    return generate_latest()


def record_token_usage(in_tokens: int, out_tokens: int) -> None:
    metrics = get_metrics()
    if metrics:
        metrics["tokens"].labels("prompt").inc(in_tokens)
        metrics["tokens"].labels("completion").inc(out_tokens)
    _otel_add("tokens", in_tokens, {"type": "prompt"})
    _otel_add("tokens", out_tokens, {"type": "completion"})


def record_step_guard(outcome: str) -> None:
    metrics = get_metrics()
    if metrics:
        metrics["guard"].labels(outcome).inc()
    _otel_add("guard", 1, {"outcome": outcome})


def record_throttle(surface: str) -> None:
    """Count one refusal by the admission governor (ADR 0024)."""
    metrics = get_metrics()
    if metrics:
        metrics["throttle"].labels(surface).inc()
    _otel_add("throttle", 1, {"surface": surface})

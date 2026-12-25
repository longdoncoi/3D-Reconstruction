"""Unit tests for the observability adapters.

``ai_assistant.observability.metrics``, ``.tracing`` and
``.langsmith_integration`` build their exporters lazily and must degrade to no-ops
when the optional SDKs are missing (they are absent from the offline CI
dependency set). These tests fake the SDK modules and the settings accessors to
pin the enabled, disabled and failure paths without importing Prometheus, OTel
or LangSmith for real.
"""
from __future__ import annotations

import json
import sys
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from ai_assistant.observability import langsmith_integration as ls_module
from ai_assistant.observability import metrics as metrics_module
from ai_assistant.observability import tracing as tracing_module


class _FakeMetric:
    def __init__(self, name: str) -> None:
        self.name = name
        self.observations: list = []

    def labels(self, *labels):
        self.observations.append(("labels", labels))
        return self

    def inc(self, amount: float = 1) -> None:
        self.observations.append(("inc", amount))

    def dec(self, amount: float = 1) -> None:
        self.observations.append(("dec", amount))

    def observe(self, value: float) -> None:
        self.observations.append(("observe", value))


class _FakePromClient:
    def __init__(self, fail: bool = False) -> None:
        self.created: dict[str, _FakeMetric] = {}
        self.created_kwargs: dict[str, dict] = {}
        self.fail = fail

    def _make(self, name, *args, **kwargs):
        metric = _FakeMetric(name)
        self.created[name] = metric
        self.created_kwargs[name] = kwargs
        return metric

    Counter = Gauge = Histogram = _make

    def generate_latest(self) -> bytes:
        if self.fail:
            raise RuntimeError("boom")
        return b"prometheus-payload"


class MetricsTests(unittest.TestCase):
    def setUp(self):
        metrics_module._metrics = None
        metrics_module._gpu_cache = None
        self.addCleanup(setattr, metrics_module, "_metrics", None)
        self.addCleanup(setattr, metrics_module, "_gpu_cache", None)

    def test_disabled_returns_empty(self):
        with mock.patch.object(metrics_module, "observability_enabled", return_value=False):
            self.assertEqual(metrics_module.get_metrics(), {})
        # Recorders and payload are all no-ops when disabled.
        with mock.patch.object(metrics_module, "observability_enabled", return_value=False):
            metrics_module.record_tool("t", True)
            metrics_module.record_approval("approved")
            metrics_module.record_schema_error("t")
            metrics_module.record_token_usage(1, 2)
            metrics_module.record_step_guard("ok")
            metrics_module.record_recovery(0.5)
            metrics_module.record_throttle("http")
            metrics_module.record_http_request("get", 503)
            metrics_module.record_http_duration("get", "/health", 0.1)
            metrics_module.track_http_in_flight(1)
            metrics_module.track_http_in_flight(-1)
            metrics_module.record_llm_request("constrained", True, 0.5)
            metrics_module.record_llm_ttft("streaming", 0.2)
            self.assertIsNone(metrics_module.prometheus_payload())

    def test_missing_sdk_falls_back_to_empty(self):
        with mock.patch.object(metrics_module, "observability_enabled", return_value=True):
            with mock.patch.dict(sys.modules, {"prometheus_client": None}):
                self.assertEqual(metrics_module.get_metrics(), {})

    def test_caches_registry(self):
        fake = _FakePromClient()
        with mock.patch.object(metrics_module, "observability_enabled", return_value=True):
            with mock.patch.dict(sys.modules, {"prometheus_client": fake}):
                first = metrics_module.get_metrics()
                second = metrics_module.get_metrics()
        self.assertIs(first, second)
        self.assertEqual(first["tool"].name, "agent_tool_calls_total")

    def test_recorders_emit_to_metrics(self):
        fake = _FakePromClient()
        with mock.patch.object(metrics_module, "observability_enabled", return_value=True):
            with mock.patch.dict(sys.modules, {"prometheus_client": fake}):
                metrics = metrics_module.get_metrics()
                metrics_module.record_tool("read", True, duration_seconds=1.5)
                metrics_module.record_tool("read", False, duration_seconds=-1)
                metrics_module.record_approval("rejected")
                metrics_module.record_schema_error("write")
                metrics_module.record_token_usage(3, 4)
                metrics_module.record_step_guard("blocked")
                metrics_module.record_recovery(0.25)
                metrics_module.record_recovery(-1)
                metrics_module.record_throttle("http")
                metrics_module.record_http_request("post", 503)
                metrics_module.record_http_duration("post", "/v1/agent/run", 1.25)
                metrics_module.record_http_duration("get", "/health", -0.5)
                metrics_module.track_http_in_flight(1)
                metrics_module.track_http_in_flight(-1)
                metrics_module.record_llm_request("constrained", True, 2.0)
                metrics_module.record_llm_request("structured", False, -1.0)
                metrics_module.record_llm_ttft("streaming", 0.4)
                metrics_module.record_llm_ttft("streaming", -0.2)
                payload = metrics_module.prometheus_payload()
        self.assertEqual(payload, b"prometheus-payload")
        self.assertEqual(
            fake.created_kwargs["agent_request_duration_seconds"]["buckets"],
            metrics_module._SECONDS_HISTOGRAM_BUCKETS,
        )
        self.assertEqual(
            fake.created_kwargs["agent_http_request_duration_seconds"]["buckets"],
            metrics_module._HTTP_LATENCY_BUCKETS,
        )
        self.assertEqual(
            fake.created_kwargs["agent_llm_ttft_seconds"]["buckets"],
            metrics_module._TTFT_BUCKETS,
        )
        self.assertIn(("labels", ("POST", "/v1/agent/run")), metrics["http_latency"].observations)
        self.assertIn(("observe", 1.25), metrics["http_latency"].observations)
        self.assertIn(("observe", 0.0), metrics["http_latency"].observations)
        self.assertIn(("inc", 1), metrics["http_in_flight"].observations)
        self.assertIn(("dec", 1), metrics["http_in_flight"].observations)
        self.assertIn(("labels", ("constrained", "success")), metrics["llm_requests"].observations)
        self.assertIn(("labels", ("structured", "error")), metrics["llm_requests"].observations)
        self.assertIn(("observe", 2.0), metrics["llm_latency"].observations)
        self.assertIn(("observe", 0.0), metrics["llm_latency"].observations)
        self.assertIn(("observe", 0.4), metrics["llm_ttft"].observations)
        self.assertIn(("observe", 0.0), metrics["llm_ttft"].observations)
        self.assertIn(("labels", ("read", "success")), metrics["tool"].observations)
        self.assertIn(("labels", ("read", "error")), metrics["tool"].observations)
        self.assertIn(("observe", 1.5), metrics["tool_latency"].observations)
        # Negative durations are clamped to zero.
        self.assertIn(("observe", 0.0), metrics["tool_latency"].observations)
        self.assertIn(("inc", 3), metrics["tokens"].observations)
        self.assertIn(("inc", 4), metrics["tokens"].observations)
        self.assertIn(("observe", 0.25), metrics["recovery"].observations)
        # Clock skew cannot produce a negative recovery window.
        self.assertIn(("observe", 0.0), metrics["recovery"].observations)
        # The admission governor's refusal counter (ADR 0024).
        self.assertIn(("labels", ("http",)), metrics["throttle"].observations)
        self.assertIn(("inc", 1), metrics["throttle"].observations)
        # HTTP response codes are a separate vocabulary from node outcomes.
        self.assertIn(("labels", ("POST", "503", "unknown")), metrics["http_requests"].observations)
        self.assertIn(("inc", 1), metrics["http_requests"].observations)

    def test_otel_meter_mirrors_all_metrics_and_clears(self):
        class _FakeInstrument:
            def __init__(self, kind: str, name: str, **kwargs) -> None:
                self.kind = kind
                self.name = name
                self.kwargs = kwargs
                self.calls: list = []

            def add(self, amount, attributes=None) -> None:
                self.calls.append(("add", amount, attributes))

            def record(self, value, attributes=None) -> None:
                self.calls.append(("record", value, attributes))

        class _FakeMeter:
            def __init__(self) -> None:
                self.instruments: dict[str, _FakeInstrument] = {}

            def create_counter(self, name: str, **kwargs) -> _FakeInstrument:
                inst = _FakeInstrument("counter", name, **kwargs)
                self.instruments[name] = inst
                return inst

            def create_histogram(self, name: str, **kwargs) -> _FakeInstrument:
                inst = _FakeInstrument("histogram", name, **kwargs)
                self.instruments[name] = inst
                return inst

            def create_up_down_counter(self, name: str, **kwargs) -> _FakeInstrument:
                inst = _FakeInstrument("up_down_counter", name, **kwargs)
                self.instruments[name] = inst
                return inst

        meter = _FakeMeter()
        self.addCleanup(metrics_module.set_otel_meter, None)
        with mock.patch.object(metrics_module, "observability_enabled", return_value=False):
            metrics_module.set_otel_meter(meter)
            metrics_module.record_otel_span_outcome("agent.plan", "success", -1.0)
            metrics_module.record_tool("read", True, duration_seconds=0.5)
            metrics_module.record_tool("read", False)
            metrics_module.record_http_request("get", 200)
            metrics_module.record_http_duration("get", "/health", 0.1)
            metrics_module.track_http_in_flight(1)
            metrics_module.track_http_in_flight(-1)
            metrics_module.record_llm_request("streaming", True, 1.5)
            metrics_module.record_llm_ttft("streaming", 0.3)
            metrics_module.record_approval("approved")
            metrics_module.record_schema_error("write")
            metrics_module.record_recovery(1.2)
            metrics_module.record_token_usage(10, 5)
            metrics_module.record_step_guard("ok")
            metrics_module.record_throttle("http")

        self.assertEqual(
            meter.instruments["agent_requests"].calls,
            [("add", 1, {"endpoint": "agent.plan", "status": "success"})],
        )
        self.assertEqual(
            meter.instruments["agent_request_duration"].calls,
            [("record", 0.0, {"endpoint": "agent.plan"})],
        )
        self.assertEqual(
            meter.instruments["agent_tool_duration"].calls,
            [("record", 0.5, {"tool": "read"})],
        )
        self.assertEqual(
            meter.instruments["agent_http_requests"].calls,
            [("add", 1, {"method": "GET", "status": "200", "route": "unknown"})],
        )
        self.assertEqual(
            meter.instruments["agent_http_request_duration"].calls,
            [("record", 0.1, {"method": "GET", "route": "/health"})],
        )
        self.assertEqual(
            meter.instruments["agent_http_in_flight_requests"].calls,
            [("add", 1, None), ("add", -1, None)],
        )
        self.assertEqual(
            meter.instruments["agent_llm_requests"].calls,
            [("add", 1, {"mode": "streaming", "outcome": "success"})],
        )
        self.assertEqual(
            meter.instruments["agent_llm_request_duration"].calls,
            [("record", 1.5, {"mode": "streaming"})],
        )
        self.assertEqual(
            meter.instruments["agent_llm_ttft"].calls,
            [("record", 0.3, {"mode": "streaming"})],
        )
        self.assertEqual(
            meter.instruments["agent_recovery"].calls,
            [("record", 1.2, None)],
        )
        self.assertEqual(
            meter.instruments["agent_tokens"].calls,
            [("add", 10, {"type": "prompt"}), ("add", 5, {"type": "completion"})],
        )
        metrics_module.set_otel_meter(None)
        self.assertEqual(metrics_module._otel_metrics, {})
        metrics_module.record_otel_span_outcome("agent.plan", "error", 0.2)

    def test_register_process_metrics_covers_psutil_and_fallbacks(self):
        import subprocess
        import tempfile
        from pathlib import Path

        created: dict[str, list] = {}

        class _Meter:
            def create_observable_gauge(self, name: str, callbacks=None, **kwargs) -> None:
                created[name] = list(callbacks or [])

            def create_observable_counter(self, name: str, callbacks=None, **kwargs) -> None:
                created[name] = list(callbacks or [])

        fake_otel_metrics = SimpleNamespace(
            Observation=lambda value, attrs=None: ("obs", value) if attrs is None else ("obs", value, attrs),
        )
        fake_proc = SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=123456),
            cpu_times=lambda: SimpleNamespace(user=1.25, system=0.75),
            num_threads=lambda: 7,
            num_fds=lambda: 42,
        )
        fake_psutil = SimpleNamespace(
            Process=lambda: fake_proc,
            disk_io_counters=lambda: SimpleNamespace(read_bytes=100, write_bytes=200),
        )

        with mock.patch.dict(
            sys.modules,
            {"opentelemetry.metrics": None, "psutil": None},
        ):
            metrics_module.register_process_metrics(_Meter())
        self.assertEqual(created, {})

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            cache_dir = data_dir / "Cache"
            cache_dir.mkdir()
            (cache_dir / "checkpoints.sqlite").write_bytes(b"1234")
            metrics_module._gpu_cache = None
            with (
                mock.patch.dict(
                    sys.modules,
                    {"opentelemetry.metrics": fake_otel_metrics, "psutil": None},
                ),
                mock.patch.object(metrics_module, "resolve_tool_binary", return_value=None),
            ):
                metrics_module.register_process_metrics(_Meter(), data_dir=data_dir, cache_dir=cache_dir)
                self.assertEqual(
                    set(created),
                    {
                        "agent_process_uptime",
                        "agent_gpu_memory_used",
                        "agent_gpu_memory_total",
                        "agent_gpu_utilization_ratio",
                        "agent_gpu_temperature",
                        "agent_gpu_power",
                        "agent_disk_total",
                        "agent_disk_used",
                        "agent_disk_free",
                        "agent_storage_file",
                    },
                )
                self.assertGreaterEqual(created["agent_process_uptime"][0](None)[0][1], 0.0)
                self.assertEqual(created["agent_gpu_memory_used"][0](None), [])
                self.assertGreater(created["agent_disk_total"][0](None)[0][1], 0)
                storage_obs = dict((attrs["store"], val) for _tag, val, attrs in created["agent_storage_file"][0](None))
                self.assertEqual(storage_obs["checkpoints"], 4)
                self.assertEqual(storage_obs["memory"], 0)

            created.clear()
            with (
                mock.patch.dict(
                    sys.modules,
                    {"opentelemetry.metrics": fake_otel_metrics, "psutil": fake_psutil},
                ),
                mock.patch.object(metrics_module, "resolve_tool_binary", return_value="nvidia-smi"),
                mock.patch.object(
                    metrics_module.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [],
                        0,
                        stdout="0, RTX 3050, 1024, 6144, 50, 42, 12.5\n",
                        stderr="",
                    ),
                ),
            ):
                metrics_module._gpu_cache = None
                metrics_module.register_process_metrics(_Meter(), data_dir=data_dir, cache_dir=cache_dir)
                self.assertEqual(
                    set(created),
                    {
                        "agent_process_uptime",
                        "agent_gpu_memory_used",
                        "agent_gpu_memory_total",
                        "agent_gpu_utilization_ratio",
                        "agent_gpu_temperature",
                        "agent_gpu_power",
                        "agent_disk_total",
                        "agent_disk_used",
                        "agent_disk_free",
                        "agent_storage_file",
                        "agent_disk_read",
                        "agent_disk_write",
                        "agent_process_resident_memory",
                        "agent_process_cpu",
                        "agent_process_threads",
                        "agent_process_open_fds",
                    },
                )
                self.assertEqual(created["agent_process_resident_memory"][0](None), [("obs", 123456)])
                self.assertEqual(created["agent_process_cpu"][0](None), [("obs", 2.0)])
                self.assertEqual(created["agent_process_threads"][0](None), [("obs", 7)])
                self.assertEqual(created["agent_process_open_fds"][0](None), [("obs", 42)])
                self.assertEqual(created["agent_disk_read"][0](None), [("obs", 100)])
                self.assertEqual(created["agent_disk_write"][0](None), [("obs", 200)])
                self.assertEqual(
                    created["agent_gpu_memory_used"][0](None),
                    [("obs", 1024.0 * 1024 * 1024, {"gpu": "0", "name": "RTX 3050"})],
                )
                self.assertEqual(
                    created["agent_gpu_utilization_ratio"][0](None),
                    [("obs", 0.5, {"gpu": "0", "name": "RTX 3050"})],
                )
                self.assertEqual(
                    created["agent_gpu_temperature"][0](None),
                    [("obs", 42.0, {"gpu": "0", "name": "RTX 3050"})],
                )
                self.assertEqual(
                    created["agent_gpu_power"][0](None),
                    [("obs", 12.5, {"gpu": "0", "name": "RTX 3050"})],
                )

    def test_gpu_probe_hides_console_window_on_windows(self):
        import subprocess
        import sys

        captured_kwargs: list[dict] = []

        def _fake_run(argv, **kwargs):
            captured_kwargs.append(kwargs)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        now = metrics_module.time.monotonic()
        with (
            mock.patch.object(metrics_module, "resolve_tool_binary", return_value="nvidia-smi"),
            mock.patch.object(metrics_module.subprocess, "run", side_effect=_fake_run),
            mock.patch.object(sys, "platform", "win32"),
        ):
            metrics_module._gpu_cache = None
            metrics_module._probe_nvidia_gpus(now=now + 500.0)

        self.assertEqual(len(captured_kwargs), 1)
        self.assertEqual(captured_kwargs[0].get("creationflags"), 0x08000000)

        captured_kwargs.clear()
        with (
            mock.patch.object(metrics_module, "resolve_tool_binary", return_value="nvidia-smi"),
            mock.patch.object(metrics_module.subprocess, "run", side_effect=_fake_run),
            mock.patch.object(sys, "platform", "linux"),
        ):
            metrics_module._gpu_cache = None
            metrics_module._probe_nvidia_gpus(now=now + 600.0)

        self.assertEqual(len(captured_kwargs), 1)
        self.assertNotIn("creationflags", captured_kwargs[0])

    def test_gpu_disk_and_fd_edge_cases(self):
        import subprocess
        from pathlib import Path

        obs = lambda value, attrs=None: ("obs", value) if attrs is None else ("obs", value, attrs)  # noqa: E731
        self.assertIsNone(metrics_module._parse_optional_float("N/A"))
        self.assertIsNone(metrics_module._parse_optional_float("not-a-float"))
        self.assertEqual(metrics_module._parse_optional_float("12.5"), 12.5)
        self.assertIsNone(metrics_module._parse_nvidia_smi_line("bad,line"))
        parsed_na = metrics_module._parse_nvidia_smi_line("0, GPU, N/A, N/A, N/A, N/A, N/A")
        if parsed_na is None:
            self.fail("Expected parsed GPU row with N/A fields")
        self.assertIsNone(parsed_na["memory_used_bytes"])
        self.assertIsNone(parsed_na["utilization_ratio"])

        now = metrics_module.time.monotonic()
        metrics_module._gpu_cache = (now, [{"gpu": "0", "name": "X", "memory_used_bytes": None}])
        self.assertEqual(len(metrics_module._probe_nvidia_gpus(now=now + 5.0)), 1)
        self.assertEqual(metrics_module._gpu_observations(obs, "memory_used_bytes"), [])

        with (
            mock.patch.object(metrics_module, "resolve_tool_binary", return_value="nvidia-smi"),
            mock.patch.object(metrics_module.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 2)),
        ):
            self.assertEqual(metrics_module._probe_nvidia_gpus(now=now + 100.0), [])

        with (
            mock.patch.object(metrics_module, "resolve_tool_binary", return_value="nvidia-smi"),
            mock.patch.object(
                metrics_module.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="err"),
            ),
        ):
            self.assertEqual(metrics_module._probe_nvidia_gpus(now=now + 200.0), [])

        with (
            mock.patch.object(metrics_module, "resolve_tool_binary", return_value="nvidia-smi"),
            mock.patch.object(
                metrics_module.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout="too,short\n0,G,1,2,3,4,5\n", stderr=""),
            ),
        ):
            rows = metrics_module._probe_nvidia_gpus(now=now + 300.0)
            self.assertEqual(len(rows), 1)
        metrics_module._gpu_cache = None

        with mock.patch.object(metrics_module.shutil, "disk_usage", side_effect=OSError("boom")):
            self.assertEqual(metrics_module._disk_usage_observations(obs, Path("."), "total"), [])

        class _Meter:
            def __init__(self) -> None:
                self.counters: dict[str, list] = {}
                self.gauges: dict[str, list] = {}

            def create_observable_gauge(self, name: str, callbacks=None, **kwargs) -> None:
                self.gauges[name] = list(callbacks or [])

            def create_observable_counter(self, name: str, callbacks=None, **kwargs) -> None:
                self.counters[name] = list(callbacks or [])

        meter = _Meter()
        with mock.patch("ai_assistant.config.paths.get_paths", side_effect=OSError("no paths")):
            self.assertEqual(metrics_module._default_storage_paths(), (None, None))
            metrics_module._register_disk_metrics(
                meter,
                obs,
                psutil_module=SimpleNamespace(disk_io_counters=lambda: None),
            )
        self.assertEqual(meter.counters["agent_disk_read"][0](None), [])
        self.assertEqual(meter.gauges, {})

        with mock.patch("ai_assistant.config.paths.get_paths", return_value=SimpleNamespace(data_dir=Path("d"), cache_dir=Path("c"))):
            self.assertEqual(metrics_module._default_storage_paths(), (Path("d"), Path("c")))

        self.assertEqual(metrics_module._open_descriptor_count(SimpleNamespace(num_handles=lambda: 9)), 9)
        self.assertIsNone(metrics_module._open_descriptor_count(SimpleNamespace()))

        # Exercise streaming token usage estimation branches.
        from ai_assistant.agents import completion as completion_module

        self.assertEqual(
            completion_module._stream_token_usage({"prompt_tokens": 11, "completion_tokens": 7}, [], ""),
            (11, 7),
        )
        self.assertEqual(
            completion_module._stream_token_usage({"prompt_tokens": 0, "completion_tokens": 0}, [], ""),
            (0, 0),
        )
        self.assertEqual(
            completion_module._stream_token_usage(None, [{"content": "abcd"}], "abcdefgh"),
            (1, 2),
        )
        self.assertEqual(
            completion_module._stream_token_usage(None, [{"content": ""}], "abcd"),
            (0, 1),
        )
        self.assertEqual(
            completion_module._stream_token_usage(None, [], ""),
            (0, 0),
        )
        recorded_stream: list[tuple[int, int]] = []
        fake_runtime = SimpleNamespace(
            llm=SimpleNamespace(
                generate=lambda **_kwargs: iter([
                    {"choices": [{"delta": {"content": "hi"}}]},
                    {"choices": [{"delta": {"content": ""}}], "usage": {"prompt_tokens": 9, "completion_tokens": 3}},
                ]),
            ),
        )
        out = completion_module.streaming_text_completion(
            [{"role": "user", "content": "hello"}],
            max_tokens=16,
            temperature=0.0,
            llm_runtime=fake_runtime,
            backend_mode_fn=lambda: "llama_cpp",
            openai_compatible_fn=lambda *_a, **_kw: {},
            record_token_usage_fn=lambda i, o: recorded_stream.append((i, o)),
            delta_sink=lambda _d: None,
            cancel_checker=lambda: False,
        )
        self.assertEqual(out, "hi")
        self.assertEqual(recorded_stream, [(9, 3)])

        recorded_empty: list[tuple[int, int]] = []
        fake_empty_runtime = SimpleNamespace(
            llm=SimpleNamespace(generate=lambda **_kwargs: iter([])),
        )
        completion_module.streaming_text_completion(
            [{"role": "user", "content": "hello"}],
            max_tokens=16,
            temperature=0.0,
            llm_runtime=fake_empty_runtime,
            backend_mode_fn=lambda: "llama_cpp",
            openai_compatible_fn=lambda *_a, **_kw: {},
            record_token_usage_fn=lambda i, o: recorded_empty.append((i, o)),
            delta_sink=lambda _d: None,
            cancel_checker=lambda: False,
        )
        self.assertEqual(recorded_empty, [])

        fake_otel = SimpleNamespace(Observation=obs)
        fake_proc_no_fd = SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=1),
            cpu_times=lambda: SimpleNamespace(user=0.0, system=0.0),
            num_threads=lambda: 1,
        )
        meter2 = _Meter()
        with (
            mock.patch.dict(
                sys.modules,
                {"opentelemetry.metrics": fake_otel, "psutil": SimpleNamespace(Process=lambda: fake_proc_no_fd, disk_io_counters=lambda: None)},
            ),
            mock.patch.object(metrics_module, "_default_storage_paths", return_value=(None, None)),
        ):
            metrics_module.register_process_metrics(meter2)
            self.assertEqual(meter2.gauges["agent_process_open_fds"][0](None), [])


class LatencyQuantileTests(unittest.TestCase):
    """SCORECARD metric #2 — a measured p95 per timed node, no PromQL round-trip.

    ``span()`` names graph nodes ``agent.<node>``; these tests pin the p95
    arithmetic, the bounded window, the prefix stripping, and the fact that an
    observability-off process measures nothing.
    """

    def setUp(self):
        metrics_module._metrics = None
        metrics_module._latency_samples = {}
        self.addCleanup(setattr, metrics_module, "_metrics", None)
        self.addCleanup(setattr, metrics_module, "_latency_samples", {})

    def _record(self, name: str, *seconds: float) -> None:
        fake = _FakePromClient()
        with (
            mock.patch.object(metrics_module, "observability_enabled", return_value=True),
            mock.patch.dict(sys.modules, {"prometheus_client": fake}),
        ):
            for value in seconds:
                metrics_module.record_latency(name, value)

    def test_p95_is_the_nearest_rank_of_the_window(self) -> None:
        self._record("agent.reason", *range(1, 101))  # 1..100
        self.assertEqual(metrics_module.p95_latency_seconds("agent.reason"), 95)

    def test_a_single_sample_is_its_own_p95(self) -> None:
        self._record("agent.reason", 0.5)
        self.assertEqual(metrics_module.p95_latency_seconds("agent.reason"), 0.5)

    def test_a_node_without_samples_is_none(self) -> None:
        self.assertIsNone(metrics_module.p95_latency_seconds("agent.plan"))

    def test_the_window_is_bounded_to_the_latest_samples(self) -> None:
        self._record("agent.tool", *range(1000))
        samples = metrics_module._latency_samples["agent.tool"]

        self.assertEqual(len(samples), metrics_module._LATENCY_WINDOW)
        self.assertEqual(min(samples), 1000 - metrics_module._LATENCY_WINDOW)

    def test_by_node_strips_the_prefix_and_skips_non_agent_nodes(self) -> None:
        self._record("agent.plan", 0.2, 0.4)
        self._record("agent.reason", 1.0)
        metrics_module._latency_samples["http.request"] = deque([9.9])

        self.assertEqual(metrics_module.p95_latency_by_node(), {"plan": 0.4, "reason": 1.0})

    def test_negative_samples_are_clamped_to_zero(self) -> None:
        self._record("agent.reflect", -5.0)
        self.assertEqual(metrics_module.p95_latency_seconds("agent.reflect"), 0.0)

    def test_observability_off_records_nothing(self) -> None:
        with mock.patch.object(metrics_module, "observability_enabled", return_value=False):
            metrics_module.record_latency("agent.reason", 1.0)
        self.assertEqual(metrics_module._latency_samples, {})


class CurrentTraceparentTests(unittest.TestCase):
    """The outbound trace header is well-formed or absent — never faked."""

    def _fake_span(self, context):
        fake_trace = SimpleNamespace(get_current_span=lambda: SimpleNamespace(get_span_context=lambda: context))
        return SimpleNamespace(trace=fake_trace)

    def test_no_sdk_importable_returns_none(self) -> None:
        with mock.patch.dict(sys.modules, {"opentelemetry": None}):
            self.assertIsNone(tracing_module.current_traceparent())

    def test_an_invalid_span_context_returns_none(self) -> None:
        fake_otel = self._fake_span(SimpleNamespace(is_valid=False))
        with mock.patch.dict(sys.modules, {"opentelemetry": fake_otel, "opentelemetry.trace": fake_otel.trace}):
            self.assertIsNone(tracing_module.current_traceparent())

    def test_a_valid_span_formats_the_traceparent(self) -> None:
        context = SimpleNamespace(is_valid=True, trace_id=0xAB, span_id=0xCD, trace_flags=1)
        fake_otel = self._fake_span(context)
        with mock.patch.dict(sys.modules, {"opentelemetry": fake_otel, "opentelemetry.trace": fake_otel.trace}):
            value = tracing_module.current_traceparent()
        self.assertEqual(value, f"00-{0xAB:032x}-{0xCD:016x}-01")


class _FakeSpan:
    def __init__(self) -> None:
        self.attributes: list = []
        self.statuses: list = []
        self.entered = False
        self.exited = None

    def __enter__(self):
        self.entered = True
        return self

    def set_attribute(self, key, value):
        self.attributes.append((key, value))

    def set_status(self, status):
        self.statuses.append(status)

    def __exit__(self, *exc):
        self.exited = exc


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def start_as_current_span(self, name):
        span = _FakeSpan()
        self.spans.append(span)
        return span


class TracingTests(unittest.TestCase):
    def setUp(self):
        tracing_module._tracer = None
        self.addCleanup(setattr, tracing_module, "_tracer", None)

    def test_tracer_disabled_is_falsy(self):
        with mock.patch.object(tracing_module, "observability_enabled", return_value=False):
            self.assertFalse(tracing_module._get_tracer())

    def test_span_without_backends_is_a_noop(self):
        with mock.patch.object(tracing_module, "_get_tracer", return_value=None):
            with mock.patch.object(tracing_module, "get_metrics", return_value={}):
                with mock.patch.object(
                    tracing_module, "start_langsmith_run", return_value=None,
                ) as start_run:
                    with tracing_module.span("op", ignored=None, kept="v") as value:
                        # Neither backend is enabled: the caller gets the plain
                        # sentinel rather than a live span handle.
                        self.assertIsNone(value)
        # The LangSmith half was still consulted (and answered "disabled").
        start_run.assert_called_once_with(
            "op", "chain",
            {"attributes": {"ignored": None, "kept": "v"}},
            {"ignored": None, "kept": "v"},
        )

    def test_span_enabled_records_success(self):
        tracer = _FakeTracer()
        metrics = {"requests": _FakeMetric("req"), "latency": _FakeMetric("lat")}
        finished: list = []
        with mock.patch.object(tracing_module, "_get_tracer", return_value=tracer):
            with mock.patch.object(tracing_module, "get_metrics", return_value=metrics):
                with mock.patch.object(tracing_module, "start_langsmith_run", return_value="run-1"):
                    with mock.patch.object(
                        tracing_module, "finish_langsmith_run",
                        side_effect=lambda *a: finished.append(a),
                    ):
                        with tracing_module.span("op", kept="v", dropped=None):
                            pass
        span = tracer.spans[0]
        self.assertTrue(span.entered)
        self.assertEqual(span.attributes, [("kept", "v")])
        self.assertIn(("labels", ("op", "success")), metrics["requests"].observations)
        self.assertEqual(finished[0][0], "run-1")
        self.assertEqual(finished[0][1]["outcome"], "success")

    def test_span_enabled_records_error(self):
        tracer = _FakeTracer()
        metrics = {"requests": _FakeMetric("req"), "latency": _FakeMetric("lat")}
        finished: list = []
        with mock.patch.object(tracing_module, "_get_tracer", return_value=tracer):
            with mock.patch.object(tracing_module, "get_metrics", return_value=metrics):
                with mock.patch.object(tracing_module, "start_langsmith_run", return_value="run-2"):
                    with mock.patch.object(
                        tracing_module, "finish_langsmith_run",
                        side_effect=lambda *a: finished.append(a),
                    ):
                        with self.assertRaises(ValueError):
                            with tracing_module.span("op"):
                                raise ValueError("boom")
        span = tracer.spans[0]
        self.assertIsInstance(span.exited[1], ValueError)
        self.assertIn(("labels", ("op", "error")), metrics["requests"].observations)
        self.assertIsInstance(finished[0][2], ValueError)

    def test_unified_span_exports_node_input_and_output_to_both_backends(self):
        tracer = _FakeTracer()
        finished: list = []
        inputs = {"node": "plan", "user_request": "build a model", "iteration": 2}
        metadata = {"node": "plan", "specialist": "supervisor"}
        with mock.patch.object(tracing_module, "_get_tracer", return_value=tracer):
            with mock.patch.object(tracing_module, "get_metrics", return_value={}):
                with mock.patch.object(
                    tracing_module, "start_langsmith_run", return_value="node-run",
                ) as start_run:
                    with mock.patch.object(
                        tracing_module, "finish_langsmith_run",
                        side_effect=lambda *args: finished.append(args),
                    ):
                        with tracing_module.span(
                            "agent.plan",
                            trace_inputs=inputs,
                            trace_metadata=metadata,
                            node="plan",
                        ) as context:
                            self.assertIsNotNone(context)
                            context["outputs"] = {
                                "node": "plan",
                                "decision": "plan_created",
                                "plan": ["inspect", "build"],
                            }

        start_run.assert_called_once_with("agent.plan", "chain", inputs, metadata)
        attributes = dict(tracer.spans[0].attributes)
        self.assertEqual(attributes["agent.node.input.node"], "plan")
        self.assertIn('"user_request":"build a model"', attributes["agent.node.input.json"])
        self.assertEqual(attributes["agent.node.metadata.specialist"], "supervisor")
        self.assertIn('"node":"plan"', attributes["agent.node.metadata.json"])
        self.assertEqual(attributes["agent.node.output.decision"], "plan_created")
        self.assertIn('"plan":["inspect","build"]', attributes["agent.node.output.json"])
        self.assertEqual(attributes["agent.node.output.outcome"], "success")
        self.assertIn("agent.node.output.duration_ms", attributes)
        self.assertFalse(attributes["agent.node.input.truncated"])
        self.assertEqual(finished[0][1]["plan"], ["inspect", "build"])
        self.assertEqual(finished[0][1]["outcome"], "success")
        self.assertEqual(
            json.loads(attributes["agent.node.output.json"]),
            finished[0][1],
        )

    def test_unified_span_normalises_a_non_mapping_output(self):
        finished: list = []
        with mock.patch.object(tracing_module, "_get_tracer", return_value=None):
            with mock.patch.object(tracing_module, "get_metrics", return_value={}):
                with mock.patch.object(tracing_module, "start_langsmith_run", return_value="node-run"):
                    with mock.patch.object(
                        tracing_module, "finish_langsmith_run",
                        side_effect=lambda *args: finished.append(args),
                    ):
                        with tracing_module.span("agent.reason", trace_inputs={"node": "reason"}) as context:
                            self.assertIsNotNone(context)
                            context["outputs"] = "complete"
        self.assertEqual(finished[0][1]["value"], "complete")

    def test_otel_payload_preview_is_bounded_and_serialisation_safe(self):
        original_limit = tracing_module._TRACE_ATTRIBUTE_LIMIT
        self.addCleanup(setattr, tracing_module, "_TRACE_ATTRIBUTE_LIMIT", original_limit)
        tracing_module._TRACE_ATTRIBUTE_LIMIT = 10
        preview, truncated = tracing_module._trace_payload_text({"long": "x" * 30})
        self.assertTrue(truncated)
        self.assertTrue(preview.endswith("... [truncated]"))

        recursive: dict = {}
        recursive["self"] = recursive
        fallback, fallback_truncated = tracing_module._trace_payload_text(recursive)
        self.assertTrue(fallback_truncated)
        self.assertIn("{'self':", fallback)

    def test_otel_payload_attribute_helper_ignores_non_spans(self):
        self.assertIsNone(
            tracing_module._set_trace_payload_attributes(None, "agent.node.input", {"node": "plan"})
        )
        self.assertIsNone(
            tracing_module._set_trace_payload_attributes(object(), "agent.node.input", {"node": "plan"})
        )

    def test_otel_payload_scrubs_pii_and_can_be_disabled(self):
        span = _FakeSpan()
        payload = {
            "user_request": "email alice@example.com from 10.2.3.4",
            "api_key": "secret1234567890",
            "iteration": 1,
        }
        with mock.patch.object(tracing_module, "trace_payloads_enabled", return_value=True):
            tracing_module._set_trace_payload_attributes(span, "agent.node.input", payload)
        attrs = dict(span.attributes)
        self.assertNotIn("alice@example.com", attrs["agent.node.input.json"])
        self.assertNotIn("10.2.3.4", attrs["agent.node.input.json"])
        self.assertIn("[REDACTED_EMAIL]", attrs["agent.node.input.user_request"])
        self.assertIn("[REDACTED_IP]", attrs["agent.node.input.user_request"])
        self.assertEqual(attrs["agent.node.input.iteration"], 1)

        disabled_span = _FakeSpan()
        with mock.patch.object(tracing_module, "trace_payloads_enabled", return_value=False):
            tracing_module._set_trace_payload_attributes(disabled_span, "agent.node.input", payload)
        self.assertEqual(disabled_span.attributes, [])

    def test_mark_span_error_if_needed_covers_outcomes_and_sdk_fallback(self):
        fake_trace = SimpleNamespace(
            StatusCode=SimpleNamespace(ERROR="ERROR"),
            Status=lambda code, desc: (code, desc),
        )
        ok_span = _FakeSpan()
        with mock.patch.dict(sys.modules, {"opentelemetry.trace": fake_trace}):
            tracing_module._mark_span_error_if_needed(ok_span, "success", {"decision": "ok"})
            tracing_module._mark_span_error_if_needed(object(), "error", {})
            err_span = _FakeSpan()
            tracing_module._mark_span_error_if_needed(
                err_span,
                "success",
                {"error": "token=abcdefgh12345678"},
            )
            flag_span = _FakeSpan()
            tracing_module._mark_span_error_if_needed(flag_span, "success", {"success": False})
        self.assertEqual(ok_span.statuses, [])
        self.assertEqual(err_span.statuses[0][0], "ERROR")
        self.assertNotIn("abcdefgh12345678", err_span.statuses[0][1])
        self.assertEqual(flag_span.statuses, [("ERROR", "error")])

        missing_sdk_span = _FakeSpan()
        with mock.patch.dict(sys.modules, {"opentelemetry.trace": None}):
            tracing_module._mark_span_error_if_needed(missing_sdk_span, "error", {})
        self.assertEqual(missing_sdk_span.statuses, [])

    def test_langsmith_trace_disabled_yields_empty_context(self):
        with mock.patch.object(tracing_module, "start_langsmith_run", return_value=None):
            with tracing_module.langsmith_trace("run") as context:
                context["outputs"]["x"] = 1
        self.assertIsNone(context["run_id"])

    def test_langsmith_trace_enabled_finishes_run(self):
        finished: list = []
        with mock.patch.object(tracing_module, "start_langsmith_run", return_value="run-3"):
            with mock.patch.object(
                tracing_module, "finish_langsmith_run",
                side_effect=lambda *a: finished.append(a),
            ):
                with tracing_module.langsmith_trace("run") as context:
                    self.assertEqual(context["run_id"], "run-3")
                    context["outputs"]["answer"] = 42
        self.assertEqual(finished[0][0], "run-3")
        self.assertEqual(finished[0][1], {"answer": 42})

    def test_langsmith_trace_propagates_error_and_finishes(self):
        finished: list = []
        with mock.patch.object(tracing_module, "start_langsmith_run", return_value="run-4"):
            with mock.patch.object(
                tracing_module, "finish_langsmith_run",
                side_effect=lambda *a: finished.append(a),
            ):
                with self.assertRaises(ValueError):
                    with tracing_module.langsmith_trace("run"):
                        raise ValueError("boom")
        self.assertIsInstance(finished[0][2], ValueError)


class _FakeLsClient:
    """Models the current SDK (``create_run(id=…)`` / ``update_run(run_id=…)``).

    ``create_signature``/``update_signature`` let a test simulate the older
    clients that used the opposite keyword, exercising the fallback branches.
    """

    def __init__(self, *, create_signature="id", update_signature="run_id",
                 fail=False, client_fail=False):
        self.create_signature = create_signature
        self.update_signature = update_signature
        self.fail = fail
        self.client_fail = client_fail
        self.runs: list[dict] = []
        self.updated: list[dict] = []
        self.feedback: list[dict] = []

    def create_run(self, **payload):
        if self.client_fail:
            raise RuntimeError("nope")
        if self.create_signature not in payload:
            msg = f"{self.create_signature} required"
            raise TypeError(msg)
        self.runs.append(payload)

    def update_run(self, **payload):
        if self.client_fail:
            raise RuntimeError("nope")
        if self.update_signature not in payload:
            msg = f"{self.update_signature} required"
            raise TypeError(msg)
        self.updated.append(payload)

    def create_feedback(self, **payload):
        if self.fail:
            raise RuntimeError("nope")
        self.feedback.append(payload)


class LangsmithIntegrationTests(unittest.TestCase):
    def setUp(self):
        ls_module._initialized = False
        ls_module._client_settings = None
        ls_module._langsmith_client = None
        token = ls_module._active_langsmith_run.set(None)
        # Disable real settings for every test; specific tests override this.
        settings_patcher = mock.patch.object(ls_module, "langsmith_settings", return_value=None)
        settings_patcher.start()

        def _restore():
            ls_module._initialized = False
            ls_module._client_settings = None
            ls_module._langsmith_client = None
            ls_module._active_langsmith_run.reset(token)
            settings_patcher.stop()

        self.addCleanup(_restore)

    def _enable_client(self, client) -> None:
        ls_module._initialized = True
        ls_module._client_settings = {"project": "proj"}
        ls_module._langsmith_client = client

    def test_disabled_client_is_none(self):
        with mock.patch.object(ls_module, "langsmith_settings", return_value=None):
            self.assertIsNone(ls_module._get_client())
            self.assertFalse(ls_module.langsmith_available())
            self.assertIsNone(ls_module.get_langsmith_client())

    def test_client_built_from_settings(self):
        created: list = []

        class _Client:
            def __init__(self, **kwargs):
                created.append(kwargs)

        fake_module = SimpleNamespace(Client=_Client)
        with mock.patch.object(
            ls_module, "langsmith_settings",
            return_value={"api_key": "k", "endpoint": "http://ls"},
        ):
            with mock.patch.dict(sys.modules, {"langsmith": fake_module}):
                client = ls_module._get_client()
        self.assertIsInstance(client, _Client)
        self.assertEqual(created, [{"api_key": "k", "api_url": "http://ls"}])
        self.assertTrue(ls_module.langsmith_available())

    def test_client_build_failure_is_swallowed(self):
        class _Client:
            def __init__(self, **kwargs):
                msg = "cannot connect"
                raise RuntimeError(msg)

        with mock.patch.object(
            ls_module, "langsmith_settings",
            return_value={"api_key": "k", "endpoint": "http://ls"},
        ):
            with mock.patch.dict(sys.modules, {"langsmith": SimpleNamespace(Client=_Client)}):
                self.assertIsNone(ls_module._get_client())

    def test_start_run_disabled(self):
        self.assertIsNone(ls_module.start_langsmith_run("n", "chain", {}))

    def test_start_run_success_and_metadata(self):
        client = _FakeLsClient()
        self._enable_client(client)
        run_id = ls_module.start_langsmith_run("n", "chain", {"q": 1}, {"m": True})
        self.assertIsNotNone(run_id)
        self.assertEqual(client.runs[0]["name"], "n")
        self.assertEqual(client.runs[0]["project_name"], "proj")
        self.assertEqual(client.runs[0]["extra"], {"metadata": {"m": True}})

    def test_start_run_adds_parent_when_active(self):
        client = _FakeLsClient()
        self._enable_client(client)
        ls_module._active_langsmith_run.set("parent-1")
        ls_module.start_langsmith_run("n", "chain", {})
        self.assertEqual(client.runs[0]["parent_run_id"], "parent-1")

    def test_start_run_legacy_signature_fallback(self):
        client = _FakeLsClient(create_signature="run_id")
        self._enable_client(client)
        run_id = ls_module.start_langsmith_run("n", "chain", {})
        self.assertIsNotNone(run_id)
        self.assertIn("run_id", client.runs[0])

    def test_start_run_generic_failure_returns_none(self):
        client = _FakeLsClient(client_fail=True)
        self._enable_client(client)
        self.assertIsNone(ls_module.start_langsmith_run("n", "chain", {}))

    def test_finish_run_disabled(self):
        # setUp leaves tracing disabled, so there is no client to talk to …
        self.assertIsNone(ls_module._get_client())
        # … and the finish path degrades to a no-op instead of inventing one.
        self.assertIsNone(ls_module.finish_langsmith_run("run", {}))

    def test_finish_run_success_and_error(self):
        client = _FakeLsClient()
        self._enable_client(client)
        ls_module.finish_langsmith_run("run-1", {"ok": True})
        ls_module.finish_langsmith_run("run-2", {}, ValueError("boom"))
        self.assertEqual(client.updated[0]["run_id"], "run-1")
        self.assertEqual(client.updated[1]["error"], "boom")

    def test_finish_run_legacy_signature_fallback(self):
        client = _FakeLsClient(update_signature="id")
        self._enable_client(client)
        ls_module.finish_langsmith_run("run-1", {})
        self.assertIn("id", client.updated[0])

    def test_finish_run_generic_failure_is_swallowed(self):
        client = _FakeLsClient()
        self._enable_client(client)
        with mock.patch.object(
            client, "update_run", side_effect=RuntimeError("nope"),
        ) as attempted:
            self.assertIsNone(ls_module.finish_langsmith_run("run", {}))
        # The swallow wraps a real, correctly-shaped attempt rather than a
        # call that never happened.
        attempted.assert_called_once_with(run_id="run", outputs={})

    def test_feedback_disabled(self):
        self.assertFalse(ls_module.record_langsmith_feedback("k"))

    def test_feedback_needs_active_run(self):
        self._enable_client(_FakeLsClient())
        self.assertFalse(ls_module.record_langsmith_feedback("k"))

    def test_feedback_success_with_optional_fields(self):
        client = _FakeLsClient()
        self._enable_client(client)
        ls_module._active_langsmith_run.set("run-x")
        ok = ls_module.record_langsmith_feedback("quality", score=0.9, value="v", comment="c")
        self.assertTrue(ok)
        self.assertEqual(client.feedback[0]["score"], 0.9)
        self.assertEqual(client.feedback[0]["value"], "v")
        self.assertEqual(client.feedback[0]["comment"], "c")

    def test_feedback_explicit_run_id(self):
        client = _FakeLsClient()
        self._enable_client(client)
        self.assertTrue(ls_module.record_langsmith_feedback("k", run_id="explicit"))
        self.assertEqual(client.feedback[0]["run_id"], "explicit")

    def test_feedback_failure_returns_false(self):
        self._enable_client(_FakeLsClient(fail=True))
        self.assertFalse(ls_module.record_langsmith_feedback("k", run_id="x"))


if __name__ == "__main__":
    unittest.main()

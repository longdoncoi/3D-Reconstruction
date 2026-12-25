# AI Assistant Observability Stack

End-to-end OpenTelemetry routing and Grafana observability stack:

```text
ai-assistant (OTLP/HTTP)
  ├── Traces  (/v1/traces)  ──► otel-collector:4318 ──(OTLP/gRPC)──► jaeger:4317
  ├── Metrics (/v1/metrics) ──► otel-collector:4318 ──(scrape :8889)► prometheus:9090 ─► alertmanager:9093
  └── Logs    (/v1/logs)    ──► otel-collector:4318 ──(OTLP/HTTP)──► loki:3100/otlp
                                                                          │
Grafana (:3000) ◄── PromQL (Prometheus) + LogQL (Loki) + Traces (Jaeger) ─┘
```

## Quick Start

From `AIAssistant/`:

```powershell
# Desktop-local mode (Qt/Python server running on host -> localhost:4318)
# Includes in-app GPU/VRAM (nvidia-smi TTL-cached), Disk, SQLite/RAG cache sizes, and Alertmanager
docker compose -f compose.observability.yaml up -d

# Full-container mode (ai-assistant + OTel Collector + Prometheus + Alertmanager + Loki + Jaeger + Grafana)
docker compose -f compose.yaml -f compose.observability.yaml -f compose.observability.app.yaml up -d

# Linux production exporters (adds node-exporter, cAdvisor; add `--profile gpu` for DCGM exporter)
docker compose -f compose.yaml -f compose.observability.yaml -f compose.observability.app.yaml -f compose.observability.linux.yaml --profile gpu up -d
```

Check health from host:

```powershell
curl http://127.0.0.1:13133/   # OTel Collector health_check
curl http://127.0.0.1:9090/-/healthy
curl http://127.0.0.1:9093/-/healthy
curl http://127.0.0.1:3100/ready
curl http://127.0.0.1:3000/api/health
```

## Endpoints (loopback only)

| Service | URL | Purpose |
|---------|-----|---------|
| Grafana | http://127.0.0.1:3000 | Provisioned dashboard (`AI Assistant — Observability`) & Explore |
| Prometheus | http://127.0.0.1:9090 | PromQL queries, recording rules & SLO/infrastructure alerts (`alerts.yml`) |
| Alertmanager | http://127.0.0.1:9093 | Alert routing, grouping, and inhibition (`alertmanager.yml`) |
| Loki | http://127.0.0.1:3100 | Native OTLP log ingestion (`/otlp/v1/logs`) & LogQL API |
| Jaeger | http://127.0.0.1:16686 | Trace search & flame graphs |
| OTel Collector | http://127.0.0.1:4318 / :4317 | OTLP HTTP & gRPC receivers |

Set `GRAFANA_ADMIN_PASSWORD` in `AIAssistant/.env` before running in any shared environment.
Prometheus enforces both time (`PROMETHEUS_RETENTION_TIME`, default `15d`) and size
(`PROMETHEUS_RETENTION_SIZE`, default `5GB`) TSDB retention caps.
Jaeger persists spans across container restarts using Badger storage (`jaeger_data`
named volume at `/badger`, initialized for non-root UID `10001` by `jaeger-init`)
with `JAEGER_RETENTION_TTL` (default `168h0m0s`, matching Loki's `168h` retention).

## Correlation

- **Loki → Jaeger:** Derived fields link both structured metadata `trace_id` and text `trace_id=<32-hex>` directly to Jaeger.
- **Jaeger → Loki:** `tracesToLogsV2` filters Loki logs by `trace_id` and `service_name`.
- **Jaeger → Prometheus:** `tracesToMetrics` filters spans by `$${__tags}` (`service_name`) across `agent_http_requests_total` and `agent_request_duration_seconds_bucket`.
- **Prometheus → Jaeger:** `exemplarTraceIdDestinations` links `trace_id` exemplars to Jaeger (Prometheus runs with `--enable-feature=exemplar-storage`).

## Key Metrics & Alerts

All histograms share explicit second-based buckets (`HISTOGRAM_BUCKETS` in
`src/ai_assistant/observability/metrics.py`, extended to `300s` for multi-step
agentic/LLM runs) across both direct `/metrics` and OTel `MeterProvider` views
(overriding the SDK's millisecond defaults):

- **HTTP (RED):** `agent_http_requests_total` (labeled by `method`, `status`, `route`),
  `agent_http_request_duration_seconds`, `agent_http_in_flight_requests`,
  `agent_http_throttled_total` (`surface="http"|"run_budget"`)
- **Agent & Tools:** `agent_requests_total`, `agent_request_duration_seconds`,
  `agent_tool_calls_total`, `agent_tool_duration_seconds`,
  `agent_schema_errors_total`, `agent_step_action_guard_total`,
  `agent_approval_decisions_total`, `agent_recovery_seconds`
- **LLM (agent + `/v1/chat/completions`):** `agent_llm_requests_total`,
  `agent_llm_request_duration_seconds`, `agent_llm_ttft_seconds`, `agent_tokens_total`
  (including local streaming token estimates when the backend omits `usage`)
- **Process & Runtime (OTel observable; requires `psutil`):**
  `agent_process_resident_memory_bytes`, `agent_process_cpu_seconds_total`,
  `agent_process_uptime_seconds`, `agent_process_threads`, `agent_process_open_fds`
- **GPU & VRAM (in-app TTL-cached `nvidia-smi` OR Linux `dcgm-exporter`):**
  `agent_gpu_memory_used_bytes`, `agent_gpu_memory_total_bytes`,
  `agent_gpu_utilization_ratio`, `agent_gpu_temperature_celsius`, `agent_gpu_power_watts`
- **Disk, Storage & I/O (in-app OR Linux `node-exporter`):**
  `agent_disk_total_bytes`, `agent_disk_used_bytes`, `agent_disk_free_bytes`,
  `agent_storage_file_bytes` (`checkpoints`, `memory`, `tasks`, `rag_cache`),
  `agent_disk_read_bytes_total`, `agent_disk_write_bytes_total`
- **Pipeline & TSDB health:** `otelcol_exporter_send_failed_*`,
  `otelcol_receiver_refused_*`, `otelcol_exporter_queue_size` /
  `otelcol_exporter_queue_capacity`, `otelcol_process_memory_rss`, `up`,
  `prometheus_tsdb_head_chunks_storage_size_bytes`, `prometheus_tsdb_wal_storage_size_bytes`

Prometheus `alerts.yml` defines three rule groups:
- `ai-assistant-recording`: precomputed HTTP/LLM/tool ratios, p95 latency, GPU VRAM ratio, disk free ratio
- `ai-assistant-slo`: throttle/503/5xx (with min-traffic guards), split probe/HTTP/agent p95 latency, `AIAssistantTelemetryAbsent`, Collector health/RSS/queue alerts
- `ai-assistant-infrastructure`: `HighGpuVramUsage`, `HighGpuTemperature`, `LowDiskSpace`, `DiskFillingFast`

## LogQL, Trace Sampling & Privacy Hardening

- **Trace payload scrubbing:** Node span payloads are scrubbed via `scrub_pii()`
  and can be completely disabled in production with `AGENT_TRACE_PAYLOADS=0`.
- **Collector filtering & sampling:** `filter/drop_probes` drops `/health`, `/ready`,
  and `/metrics` spans; `tail_sampling` keeps 100% of `ERROR` spans and traces
  slower than `2s` (tune `default-sample-policy` to `5–10%` in high-traffic prod).
- **Log redaction:** `transform/redact_logs` scrubs secrets, emails, and IPv4
  addresses before records reach Loki.
- **Loki cardinality, severity mapping & ruler:** `ignore_defaults: true` keeps only
  `service.name` and `deployment.environment` indexed (moving `service.instance.id`
  to structured metadata). Because OpenTelemetry Python maps `WARNING` → `WARN` and
  `CRITICAL` → `FATAL`, Grafana LogQL panels/variables match `WARN|WARNING` and
  `ERROR|CRITICAL|FATAL`, and `observability/loki/rules/fake/ai-assistant-logs.yml`
  defines LogQL alert rules (`HighErrorLogRate`, `UnhandledExceptionBurst`,
  `AuthFailureSpike`).
- **Prometheus label hygiene:** `metric_relabel_configs` drops pure duplicate/SDK
  noise labels (`exported_instance`, `exported_job`, `telemetry_sdk_*`) while
  retaining `service_instance_id` for multi-replica collision safety.
- **Production note:** For multi-replica horizontal scale, replace single-node
  Jaeger Badger with Tempo/OpenSearch, move Loki to object storage with auth/TLS,
  and replace Alertmanager's `default-null` receiver with your ops
  webhook/Slack/PagerDuty integration.

## Optional direct `/metrics` scrape

The default pipeline pushes metrics through OpenTelemetry Collector → Prometheus.
To also scrape `ai-assistant:8080/metrics` directly, mount a read-only secret file
containing `AI_ADMIN_TOKEN` at `/etc/prometheus/secrets/ai_admin_token` and uncomment
the `ai-assistant-direct` job in `prometheus/prometheus.yml`.

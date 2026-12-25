"""Contract tests for the OpenTelemetry Collector + Grafana observability stack.

Verifies offline that:
- ``compose.observability.yaml`` wires ``ai-assistant`` to ``otel-collector``
  for traces, metrics, and logs, and keeps every published port on loopback.
- OpenTelemetry Collector routes metrics -> Prometheus, logs -> Loki (OTLP),
  and traces -> Jaeger (OTLP gRPC).
- Prometheus scrapes the Collector metrics exporter and loads SLO alert rules.
- Loki 3.x enables structured metadata and retention for native OTLP logs.
- Grafana provisions Prometheus (PromQL), Loki (LogQL), and Jaeger (traces)
  with cross-datasource correlation and a dashboard covering all three pillars.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OBS = ROOT / "observability"


class ObservabilityStackConfigTests(unittest.TestCase):
    def test_compose_overlay_wires_all_signals_and_loopback_ports(self) -> None:
        compose = yaml.safe_load((ROOT / "compose.observability.yaml").read_text(encoding="utf-8"))
        app_overlay = yaml.safe_load((ROOT / "compose.observability.app.yaml").read_text(encoding="utf-8"))
        services = compose["services"]
        for name in ("otel-collector", "prometheus", "alertmanager", "loki", "jaeger", "grafana"):
            self.assertIn(name, services)
        self.assertNotIn("ai-assistant", services)

        ai_env = app_overlay["services"]["ai-assistant"]["environment"]
        self.assertEqual(ai_env["AGENT_OBSERVABILITY"], "1")
        self.assertEqual(ai_env["AGENT_OTLP_ENDPOINT"], "http://otel-collector:4318/v1/traces")
        self.assertEqual(ai_env["AGENT_OTLP_METRICS_ENDPOINT"], "http://otel-collector:4318/v1/metrics")
        self.assertEqual(ai_env["AGENT_OTLP_LOGS_ENDPOINT"], "http://otel-collector:4318/v1/logs")
        self.assertEqual(ai_env["OTEL_SERVICE_NAME"], "ai-assistant")

        for name in ("otel-collector", "prometheus", "alertmanager", "loki", "jaeger", "grafana"):
            svc = services[name]
            self.assertIn("no-new-privileges:true", svc["security_opt"])
            for port in svc["ports"]:
                self.assertTrue(str(port).startswith("127.0.0.1:"), f"{name} port not loopback: {port}")

        self.assertIn("--enable-feature=exemplar-storage", services["prometheus"]["command"])
        self.assertTrue(
            any("--storage.tsdb.retention.size=" in arg for arg in services["prometheus"]["command"])
        )

        linux_overlay = yaml.safe_load((ROOT / "compose.observability.linux.yaml").read_text(encoding="utf-8"))
        for svc_name in ("node-exporter", "cadvisor", "dcgm-exporter"):
            self.assertIn(svc_name, linux_overlay["services"])
        self.assertEqual(linux_overlay["services"]["dcgm-exporter"]["profiles"], ["gpu"])
        self.assertTrue(
            any("/loki/rules:ro" in str(vol) for vol in services["loki"]["volumes"])
        )

        grafana_env = services["grafana"]["environment"]
        self.assertEqual(grafana_env["GF_AUTH_ANONYMOUS_ENABLED"], "false")
        self.assertEqual(grafana_env["GF_USERS_ALLOW_SIGN_UP"], "false")

        jaeger_env = services["jaeger"]["environment"]
        self.assertEqual(jaeger_env["SPAN_STORAGE_TYPE"], "badger")
        self.assertEqual(jaeger_env["BADGER_EPHEMERAL"], "false")
        self.assertEqual(jaeger_env["BADGER_DIRECTORY_VALUE"], "/badger/data")
        self.assertEqual(jaeger_env["BADGER_DIRECTORY_KEY"], "/badger/key")
        self.assertTrue(
            any("jaeger_data:/badger" in str(vol) for vol in services["jaeger"]["volumes"])
        )
        self.assertIn("jaeger-init", services)
        self.assertIn("jaeger_data", compose["volumes"])
        self.assertEqual(
            services["jaeger"]["depends_on"]["jaeger-init"]["condition"],
            "service_completed_successfully",
        )

    def test_otel_collector_routes_metrics_logs_and_traces(self) -> None:
        cfg = yaml.safe_load((OBS / "otel-collector" / "config.yaml").read_text(encoding="utf-8"))
        self.assertIn("health_check", cfg["extensions"])
        self.assertIn("otlp", cfg["receivers"])

        exporters = cfg["exporters"]
        self.assertEqual(exporters["otlp/jaeger"]["endpoint"], "jaeger:4317")
        self.assertEqual(exporters["prometheus"]["endpoint"], "0.0.0.0:8889")
        self.assertTrue(exporters["prometheus"]["resource_to_telemetry_conversion"]["enabled"])
        self.assertEqual(exporters["otlphttp/loki"]["endpoint"], "http://loki:3100/otlp")

        for processor_name in ("filter/drop_probes", "tail_sampling", "transform/redact_logs"):
            self.assertIn(processor_name, cfg["processors"])

        pipelines = cfg["service"]["pipelines"]
        self.assertEqual(pipelines["traces"]["exporters"], ["otlp/jaeger"])
        self.assertIn("filter/drop_probes", pipelines["traces"]["processors"])
        self.assertIn("tail_sampling", pipelines["traces"]["processors"])
        self.assertEqual(pipelines["metrics"]["exporters"], ["prometheus"])
        self.assertEqual(pipelines["logs"]["exporters"], ["otlphttp/loki"])
        self.assertIn("transform/redact_logs", pipelines["logs"]["processors"])
        for signal in ("traces", "metrics", "logs"):
            self.assertIn("otlp", pipelines[signal]["receivers"])

    def test_prometheus_scrapes_collector_and_loads_slo_alerts(self) -> None:
        prom = yaml.safe_load((OBS / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
        self.assertIn("/etc/prometheus/alerts.yml", prom["rule_files"])
        self.assertEqual(
            prom["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"],
            ["alertmanager:9093"],
        )
        jobs = {job["job_name"]: job for job in prom["scrape_configs"]}
        self.assertIn("otel-collector-metrics", jobs)
        self.assertEqual(
            jobs["otel-collector-metrics"]["static_configs"][0]["targets"],
            ["otel-collector:8889"],
        )
        self.assertEqual(
            jobs["otel-collector-metrics"]["metric_relabel_configs"][0]["action"],
            "labeldrop",
        )

        prom_linux = yaml.safe_load((OBS / "prometheus" / "prometheus.linux.yml").read_text(encoding="utf-8"))
        linux_jobs = {job["job_name"] for job in prom_linux["scrape_configs"]}
        for job_name in ("node-exporter", "cadvisor", "dcgm-exporter"):
            self.assertIn(job_name, linux_jobs)

        alerts = yaml.safe_load((OBS / "prometheus" / "alerts.yml").read_text(encoding="utf-8"))
        groups = {g["name"]: g for g in alerts["groups"]}
        for group_name in ("ai-assistant-recording", "ai-assistant-slo", "ai-assistant-infrastructure"):
            self.assertIn(group_name, groups)

        records = {rule["record"] for rule in groups["ai-assistant-recording"]["rules"]}
        for record_name in ("ai_assistant:gpu_vram_usage_ratio", "ai_assistant:disk_free_ratio"):
            self.assertIn(record_name, records)

        rules = {rule["alert"]: rule for rule in groups["ai-assistant-slo"]["rules"]}
        for alert_name in (
            "HighThrottleRate",
            "High503Rate",
            "High5xxErrorRatio",
            "HighProbeP95Latency",
            "HighHttpP95Latency",
            "HighAgentP95Latency",
            "HighToolErrorRate",
            "HighLlmErrorRate",
            "AIAssistantTelemetryAbsent",
            "OTelCollectorDown",
            "OTelCollectorExportFailures",
            "OTelCollectorMemoryHigh",
            "OTelCollectorQueueHigh",
        ):
            self.assertIn(alert_name, rules)
        self.assertIn("agent_http_throttled_total", rules["HighThrottleRate"]["expr"])
        self.assertIn("agent_http_requests_total", rules["High503Rate"]["expr"])
        self.assertIn("agent_http_requests_total", rules["High5xxErrorRatio"]["expr"])
        self.assertIn("agent_http_request_duration_seconds_bucket", rules["HighHttpP95Latency"]["expr"])
        self.assertIn("agent_tool_calls_total", rules["HighToolErrorRate"]["expr"])
        self.assertIn("agent_llm_requests_total", rules["HighLlmErrorRate"]["expr"])
        self.assertIn("otelcol_exporter_send_failed_spans[5m]", rules["OTelCollectorExportFailures"]["expr"])

        infra_rules = {rule["alert"]: rule for rule in groups["ai-assistant-infrastructure"]["rules"]}
        for alert_name in ("HighGpuVramUsage", "HighGpuTemperature", "LowDiskSpace", "DiskFillingFast"):
            self.assertIn(alert_name, infra_rules)

        am_cfg = yaml.safe_load((OBS / "alertmanager" / "alertmanager.yml").read_text(encoding="utf-8"))
        self.assertIn("route", am_cfg)
        self.assertIn("receivers", am_cfg)

    def test_loki_enables_structured_metadata_and_retention(self) -> None:
        loki = yaml.safe_load((OBS / "loki" / "loki-config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(loki["schema_config"]["configs"][0]["store"], "tsdb")
        self.assertEqual(loki["schema_config"]["configs"][0]["schema"], "v13")
        self.assertTrue(loki["limits_config"]["allow_structured_metadata"])
        self.assertTrue(loki["compactor"]["retention_enabled"])
        self.assertEqual(loki["compactor"]["delete_request_store"], "filesystem")
        otlp_attr_cfg = loki["limits_config"]["otlp_config"]["resource_attributes"]
        self.assertTrue(otlp_attr_cfg["ignore_defaults"])
        indexed = otlp_attr_cfg["attributes_config"][0]["attributes"]
        structured = otlp_attr_cfg["attributes_config"][1]["attributes"]
        self.assertIn("service.name", indexed)
        self.assertNotIn("service.instance.id", indexed)
        self.assertIn("service.instance.id", structured)
        self.assertTrue(loki["ruler"]["enable_api"])

        loki_rules = yaml.safe_load((OBS / "loki" / "rules" / "fake" / "ai-assistant-logs.yml").read_text(encoding="utf-8"))
        rule_names = {r["alert"]: r for r in loki_rules["groups"][0]["rules"]}
        for alert_name in ("HighErrorLogRate", "UnhandledExceptionBurst", "AuthFailureSpike"):
            self.assertIn(alert_name, rule_names)
        self.assertIn("ERROR|CRITICAL|FATAL", rule_names["HighErrorLogRate"]["expr"])

    def test_grafana_provisions_correlated_datasources_and_dashboard(self) -> None:
        ds_cfg = yaml.safe_load(
            (OBS / "grafana" / "provisioning" / "datasources" / "datasources.yml").read_text(encoding="utf-8")
        )
        datasources = {ds["uid"]: ds for ds in ds_cfg["datasources"]}
        self.assertEqual(set(datasources), {"prometheus-ds", "loki-ds", "jaeger-ds"})
        self.assertTrue(datasources["prometheus-ds"]["isDefault"])
        self.assertEqual(
            datasources["prometheus-ds"]["jsonData"]["exemplarTraceIdDestinations"][0]["datasourceUid"],
            "jaeger-ds",
        )
        loki_derived = datasources["loki-ds"]["jsonData"]["derivedFields"]
        self.assertGreaterEqual(len(loki_derived), 2)
        for field in loki_derived:
            self.assertEqual(field["datasourceUid"], "jaeger-ds")
            self.assertEqual(field["url"], "$${__value.raw}")
        jaeger_data = datasources["jaeger-ds"]["jsonData"]
        self.assertEqual(jaeger_data["tracesToLogsV2"]["datasourceUid"], "loki-ds")
        self.assertTrue(jaeger_data["tracesToLogsV2"]["filterByTraceID"])
        self.assertEqual(jaeger_data["tracesToMetrics"]["datasourceUid"], "prometheus-ds")
        for query in jaeger_data["tracesToMetrics"]["queries"]:
            self.assertIn("$${__tags}", query["query"])

        dash_provider = yaml.safe_load(
            (OBS / "grafana" / "provisioning" / "dashboards" / "dashboards.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(
            dash_provider["providers"][0]["options"]["path"],
            "/etc/grafana/provisioning/dashboards/json",
        )

        dashboard = json.loads(
            (OBS / "grafana" / "provisioning" / "dashboards" / "json" / "ai-assistant-overview.json").read_text(
                encoding="utf-8"
            )
        )
        panel_ds = {
            panel["datasource"]["uid"]
            for panel in dashboard["panels"]
            if "datasource" in panel
        }
        self.assertEqual(panel_ds, {"prometheus-ds", "loki-ds", "jaeger-ds"})
        panel_exprs = [
            target.get("expr", "")
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        ]
        for expected_metric in (
            "agent_http_requests_total",
            "agent_http_in_flight_requests",
            "agent_http_request_duration_seconds_bucket",
            "agent_requests_total",
            "agent_request_duration_seconds_bucket",
            "agent_llm_requests_total",
            "agent_llm_request_duration_seconds_bucket",
            "agent_llm_ttft_seconds_bucket",
            "agent_schema_errors_total",
            "agent_step_action_guard_total",
            "agent_process_resident_memory_bytes",
            "agent_process_cpu_seconds_total",
            "agent_process_threads",
            "agent_process_open_fds",
            "agent_gpu_memory_used_bytes",
            "agent_gpu_temperature_celsius",
            "agent_disk_free_bytes",
            "agent_storage_file_bytes",
            "agent_disk_read_bytes_total",
            "prometheus_tsdb_head_chunks_storage_size_bytes",
            "otelcol_process_memory_rss",
            "otelcol_exporter_send_failed_spans[5m]",
            "otelcol_exporter_queue_size",
            '{service_name=~"$service"}',
            'severity_text=~"ERROR|CRITICAL|FATAL"',
            'severity_text=~"WARN|WARNING"',
            'severity_text=~"WARN|WARNING|ERROR|CRITICAL|FATAL"',
            'topk(5, sum by (scope_name)',
            'trace_id=~"$trace_id"',
        ):
            self.assertTrue(
                any(expected_metric in expr for expr in panel_exprs),
                f"missing dashboard metric expression: {expected_metric}",
            )
        level_var = next(v for v in dashboard["templating"]["list"] if v["name"] == "level")
        level_values = {opt["value"] for opt in level_var["options"]}
        self.assertIn("WARN|WARNING", level_values)
        self.assertIn("CRITICAL|FATAL", level_values)
        jaeger_targets = [
            target
            for panel in dashboard["panels"]
            if panel.get("datasource", {}).get("uid") == "jaeger-ds"
            for target in panel.get("targets", [])
        ]
        self.assertTrue(any(t.get("minDuration") == "2s" for t in jaeger_targets))
        self.assertTrue(any(t.get("tags") == "error=true" for t in jaeger_targets))


if __name__ == "__main__":
    unittest.main()

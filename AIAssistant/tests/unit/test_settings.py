"""Unit tests for the centralised ``ai_assistant.settings`` accessors.

ADR 0001 requires every environment read to flow through this module, so these
tests pin the parsing semantics (defaults, bool/int coercion, filtering) for the
runtime toggles consumed by the rest of the platform. They pass explicit
``env`` mappings and never touch the real process environment.
"""
from __future__ import annotations

import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from ai_assistant.settings import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    AgentRuntimeSettings,
    ArchitectureSettings,
    a2a_allow_insecure_http,
    a2a_card_name,
    a2a_card_url,
    a2a_max_subscribers,
    a2a_outbound_token,
    a2a_remote_agent_urls,
    a2a_tenants,
    agent_bind_host,
    agent_bind_port,
    agent_write_roots,
    app_data_dir,
    apply_startup_environment_defaults,
    apply_utf8_environment_default,
    langsmith_settings,
    load_agent_runtime_settings,
    load_local_dotenv,
    lsp_binaries,
    max_request_bytes,
    observability_enabled,
    otel_service_name,
    otlp_exporter_endpoint,
    otlp_logs_endpoint,
    otlp_metrics_endpoint,
    rag_enabled,
    rate_limit_per_minute,
    task_retention_days,
    trace_payloads_enabled,
    transport_tokens,
    vision_llm_enabled,
)


class ArchitectureSettingsTests(unittest.TestCase):
    def _write(self, base: Path, name: str, body: str) -> None:
        config = base / "config"
        config.mkdir(parents=True, exist_ok=True)
        (config / name).write_text(body, encoding="utf-8")

    def test_defaults_without_config_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            # An explicitly supplied (here: absent) config tree keeps the code
            # defaults; without the override the canonical tracked config would
            # be read instead.
            with mock.patch.dict("os.environ", {}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertEqual(settings.profile, "desktop")
            self.assertTrue(settings.enable_mcp)
            self.assertTrue(settings.enable_a2a)
            self.assertFalse(settings.allow_remote_a2a)
            self.assertFalse(settings.trusted_a2a_endpoints)
            self.assertEqual(settings.allowed_plugins, frozenset({"builtin.legacy-tools"}))
            self.assertEqual(settings.allowed_origins, ())
            self.assertEqual(settings.capability_scopes, {})
            # ADR 0032: the docs surface is opt-in, never on by default.
            self.assertFalse(settings.expose_api_docs)
            self.assertEqual(settings.allowed_hosts, ())

    def test_the_docs_surface_is_opt_in(self):
        """ADR 0032: ``/docs`` is an app-level route, so the transport guard
        never reaches it. It therefore ships disabled and a deployment has to
        say so explicitly."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            self._write(base, "base.toml", '[api]\nexpose_docs = true\n')
            with mock.patch.dict("os.environ", {}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertTrue(settings.expose_api_docs)

    def test_the_environment_overrides_the_config_file_for_the_docs_surface(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            self._write(base, "base.toml", '[api]\nexpose_docs = true\n')
            # An explicitly set variable always wins — including "0", which is
            # how an operator turns the surface off for one session.
            with mock.patch.dict("os.environ", {"AGENT_EXPOSE_API_DOCS": "0"}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertFalse(settings.expose_api_docs)
            with mock.patch.dict("os.environ", {"AGENT_EXPOSE_API_DOCS": "1"}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertTrue(settings.expose_api_docs)

    def test_the_host_allow_list_is_read_from_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            with mock.patch.dict(
                "os.environ", {"AGENT_ALLOWED_HOSTS": "localhost, 127.0.0.1 ,"}, clear=True
            ):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertEqual(settings.allowed_hosts, ("localhost", "127.0.0.1"))

    def test_the_host_allow_list_falls_back_to_the_config_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            self._write(base, "base.toml", '[api]\nallowed_hosts = ["ai.internal"]\n')
            with mock.patch.dict("os.environ", {}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertEqual(settings.allowed_hosts, ("ai.internal",))

    def test_tracked_config_is_read_for_any_base_dir(self):
        """ADR 0015: ``AIAssistant/config/*.toml`` must be live, not decorative.

        The composition root passes ``AIAssistant/src`` as its base directory;
        before this contract existed that base silently dropped every TOML file
        and the platform ran with empty capabilities and an empty least-privilege
        scope map while the files sat unread on disk.
        """
        from ai_assistant.settings import settings_config_dir

        config = settings_config_dir()
        self.assertTrue((config / "base.toml").is_file(), "tracked config must exist")
        with (config / "agents.toml").open("rb") as handle:
            expected_capabilities = frozenset(tomllib.load(handle)["agents"]["capabilities"])
        with mock.patch.dict("os.environ", {}, clear=True):
            settings = ArchitectureSettings.load(config.parent / "src")
        self.assertEqual(settings.agent_capabilities, expected_capabilities)
        self.assertTrue(settings.capability_scopes, "least-privilege scope map must load")
        self.assertTrue(settings.allowed_origins, "origin allow-list must load")

    def test_reads_and_merges_config_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            self._write(base, "base.toml", """
[a2a]
trusted_endpoints = ["http://a", "http://b"]

[agents]
capabilities = ["chat", "code"]
[agents.scopes]
chat = ["read", "write"]

[api]
allowed_origins = ["http://localhost"]

[plugins]
enabled = ["builtin.legacy-tools", "custom.tools"]
""")
            # Tables are merged per top-level key, so the profile file owns
            # the entire ``[runtime]`` table.
            self._write(base, "desktop.toml", """
[runtime]
enable_mcp = false
enable_a2a = false
allow_remote_a2a = true
""")
            with mock.patch.dict("os.environ", {"AI_ASSISTANT_PROFILE": "Desktop"}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertEqual(settings.profile, "desktop")
            self.assertFalse(settings.enable_mcp)
            self.assertFalse(settings.enable_a2a)
            self.assertTrue(settings.allow_remote_a2a)
            self.assertEqual(settings.trusted_a2a_endpoints, frozenset({"http://a", "http://b"}))
            self.assertEqual(settings.agent_capabilities, frozenset({"chat", "code"}))
            self.assertEqual(settings.capability_scopes["chat"], frozenset({"read", "write"}))
            self.assertEqual(settings.allowed_origins, ("http://localhost",))
            self.assertIn("custom.tools", settings.allowed_plugins)

    def test_ignores_non_list_scope_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            self._write(base, "base.toml", """
[agents.scopes]
good = ["read"]
bad = "oops"
""")
            with mock.patch.dict("os.environ", {}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertEqual(set(settings.capability_scopes), {"good"})

    def test_app_data_dir_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "AIAssistant"
            base.mkdir()
            data = Path(tmp) / "data"
            with mock.patch.dict("os.environ", {"APP_DATA_DIR": str(data)}, clear=True):
                settings = ArchitectureSettings.load(base, config_dir=base / "config")
            self.assertEqual(settings.data_dir, data / "AIAssistant")


class AgentRuntimeSettingsTests(unittest.TestCase):
    def test_defaults(self):
        settings = AgentRuntimeSettings.from_env({})
        self.assertTrue(settings.sandbox_enabled)
        self.assertEqual(settings.sandbox_runtime, "local")
        self.assertEqual(settings.sandbox_image, "python:3.11-slim")
        self.assertEqual(settings.max_write_bytes, 1048576)
        self.assertEqual(settings.checkpoint_backend, "memory")
        self.assertEqual(settings.checkpoint_url, "")
        self.assertEqual(settings.memory_path, "Cache/memory.sqlite")
        self.assertEqual(
            AgentRuntimeSettings.from_env({"AGENT_MEMORY_PATH": "  "}).memory_path,
            "Cache/memory.sqlite",
        )
        self.assertFalse(settings.native_tool_calls)
        # The sandbox gate defaults to *on*: an allow-list is not an OS
        # boundary, so a deployment that says nothing gets the isolated
        # runtime. The local desktop opts out explicitly (ADR 0023).
        self.assertTrue(settings.sandbox_require_isolation)
        # The checkpoint gate stays off by default so the desktop distribution
        # keeps working without a database (ADR 0023).
        self.assertFalse(settings.checkpoint_required)
        self.assertEqual(settings.max_concurrent_runs, 0)
        self.assertEqual(settings.parallel_max, 4)

    def test_the_parallel_width_is_clamped_on_the_way_in(self):
        """ADR 0044 §4: an operator can lower the fan-out, never exceed the cap."""
        self.assertEqual(load_agent_runtime_settings({"AGENT_PARALLEL_MAX": "0"}).parallel_max, 1)
        self.assertEqual(load_agent_runtime_settings({"AGENT_PARALLEL_MAX": "99"}).parallel_max, 8)
        self.assertEqual(load_agent_runtime_settings({"AGENT_PARALLEL_MAX": "3"}).parallel_max, 3)

    def test_the_sandbox_gate_can_be_switched_off_explicitly(self):
        """The opt-out is a decision, not a default: it has to be written down."""
        settings = load_agent_runtime_settings({"AGENT_SANDBOX_REQUIRE_ISOLATION": "0"})
        self.assertFalse(settings.sandbox_require_isolation)

    def test_overrides_and_casefold(self):
        env = {
            "AGENT_SANDBOX_ENABLED": "0",
            "AGENT_SANDBOX_RUNTIME": "DOCKER",
            "AGENT_MAX_WRITE_BYTES": "2048",
            "AGENT_CHECKPOINT_BACKEND": "SQLITE",
            "AGENT_MEMORY_PATH": "state/remember.sqlite",
            "AGENT_NATIVE_TOOL_CALLS": "1",
            "AGENT_SANDBOX_REQUIRE_ISOLATION": "1",
            "AGENT_CHECKPOINT_REQUIRED": "1",
            "AGENT_MAX_CONCURRENT_RUNS": "4",
        }
        settings = load_agent_runtime_settings(env)
        self.assertFalse(settings.sandbox_enabled)
        self.assertEqual(settings.sandbox_runtime, "docker")
        self.assertEqual(settings.max_write_bytes, 2048)
        self.assertEqual(settings.checkpoint_backend, "sqlite")
        self.assertEqual(settings.memory_path, "state/remember.sqlite")
        self.assertTrue(settings.native_tool_calls)
        self.assertTrue(settings.sandbox_require_isolation)
        self.assertTrue(settings.checkpoint_required)
        self.assertEqual(settings.max_concurrent_runs, 4)

    def test_from_env_uses_process_environment(self):
        with mock.patch.dict("os.environ", {"AGENT_MAX_WRITE_BYTES": "99"}):
            self.assertEqual(load_agent_runtime_settings().max_write_bytes, 99)

    def test_rate_limit_defaults_to_disabled(self):
        self.assertEqual(rate_limit_per_minute({}), 0)

    def test_rate_limit_reads_the_environment(self):
        self.assertEqual(rate_limit_per_minute({"AGENT_RATE_LIMIT_PER_MINUTE": "120"}), 120)


class ObservabilityToggleTests(unittest.TestCase):
    def test_default_disabled(self):
        self.assertFalse(observability_enabled({}))

    def test_enabled(self):
        self.assertTrue(observability_enabled({"AGENT_OBSERVABILITY": "1"}))
        self.assertFalse(observability_enabled({"AGENT_OBSERVABILITY": "true"}))


class OtlpExporterEndpointTests(unittest.TestCase):
    def test_ignored_while_observability_is_off(self):
        """No spans are produced, so an endpoint would export nothing."""
        self.assertIsNone(otlp_exporter_endpoint({"AGENT_OTLP_ENDPOINT": "http://c:4318/v1/traces"}))

    def test_blank_endpoint_is_none(self):
        env = {"AGENT_OBSERVABILITY": "1", "AGENT_OTLP_ENDPOINT": "  "}
        self.assertIsNone(otlp_exporter_endpoint(env))

    def test_configured_endpoint_is_returned_stripped(self):
        env = {"AGENT_OBSERVABILITY": "1", "AGENT_OTLP_ENDPOINT": " http://c:4318/v1/traces "}
        self.assertEqual(otlp_exporter_endpoint(env), "http://c:4318/v1/traces")

    def test_observability_without_an_endpoint_is_none(self):
        self.assertIsNone(otlp_exporter_endpoint({"AGENT_OBSERVABILITY": "1"}))

    def test_otel_service_name_defaults_and_strips(self):
        self.assertEqual(otel_service_name({}), "ai-assistant")
        self.assertEqual(otel_service_name({"OTEL_SERVICE_NAME": "  "}), "ai-assistant")
        self.assertEqual(otel_service_name({"OTEL_SERVICE_NAME": " custom-svc "}), "custom-svc")

    def test_metrics_and_logs_endpoints_respect_toggle_and_override(self):
        self.assertIsNone(otlp_metrics_endpoint({"AGENT_OTLP_ENDPOINT": "http://c:4318/v1/traces"}))
        self.assertIsNone(otlp_logs_endpoint({"AGENT_OTLP_ENDPOINT": "http://c:4318/v1/traces"}))
        derived_env = {"AGENT_OBSERVABILITY": "1", "AGENT_OTLP_ENDPOINT": "http://c:4318/v1/traces"}
        self.assertEqual(otlp_metrics_endpoint(derived_env), "http://c:4318/v1/metrics")
        self.assertEqual(otlp_logs_endpoint(derived_env), "http://c:4318/v1/logs")
        override_env = {
            **derived_env,
            "AGENT_OTLP_METRICS_ENDPOINT": " http://m:4318/v1/metrics ",
            "AGENT_OTLP_LOGS_ENDPOINT": " http://l:4318/v1/logs ",
        }
        self.assertEqual(otlp_metrics_endpoint(override_env), "http://m:4318/v1/metrics")
        self.assertEqual(otlp_logs_endpoint(override_env), "http://l:4318/v1/logs")
        non_standard = {"AGENT_OBSERVABILITY": "1", "AGENT_OTLP_ENDPOINT": "http://c:4318/custom"}
        self.assertIsNone(otlp_metrics_endpoint(non_standard))
        self.assertIsNone(otlp_logs_endpoint(non_standard))

    def test_trace_payloads_enabled_defaults_on_and_respects_falsey_values(self):
        self.assertTrue(trace_payloads_enabled({}))
        self.assertTrue(trace_payloads_enabled({"AGENT_TRACE_PAYLOADS": "1"}))
        for raw in ("0", "false", "FALSE", "no", "off"):
            self.assertFalse(trace_payloads_enabled({"AGENT_TRACE_PAYLOADS": raw}))


class LangsmithSettingsTests(unittest.TestCase):
    def test_disabled_returns_none(self):
        self.assertIsNone(langsmith_settings({}))
        self.assertIsNone(langsmith_settings({"LANGSMITH_TRACING": "true"}))

    def test_requires_api_key(self):
        self.assertIsNone(langsmith_settings({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": ""}))

    def test_returns_project_and_endpoint(self):
        result = langsmith_settings({
            "LANGSMITH_TRACING": "YES",
            "LANGSMITH_API_KEY": "secret",
            "LANGSMITH_PROJECT": "proj",
            "LANGSMITH_ENDPOINT": "http://ls",
        })
        self.assertEqual(result, {"project": "proj", "api_key": "secret", "endpoint": "http://ls"})

    def test_defaults(self):
        result = langsmith_settings({"LANGSMITH_TRACING": "1", "LANGSMITH_API_KEY": "k"})
        self.assertEqual(result["project"], "3d-reconstruction")
        self.assertEqual(result["endpoint"], "https://api.smith.langchain.com")


class A2ASettingsTests(unittest.TestCase):
    def test_remote_agent_urls_filters_blanks(self):
        self.assertEqual(a2a_remote_agent_urls({}), ())
        self.assertEqual(
            a2a_remote_agent_urls({"A2A_REMOTE_AGENTS": " http://a , ,http://b "}),
            ("http://a", "http://b"),
        )

    def test_card_name_and_url(self):
        self.assertEqual(a2a_card_name({}), "3D-Reconstruction AI Assistant")
        self.assertEqual(a2a_card_name({"A2A_CARD_NAME": "X"}), "X")
        self.assertEqual(a2a_card_url({}), "http://127.0.0.1:8080")
        self.assertEqual(a2a_card_url({"A2A_CARD_URL": "http://x"}), "http://x")


class AgentWriteRootsTests(unittest.TestCase):
    def test_default_roots(self):
        roots = agent_write_roots({})
        self.assertIn("src", roots)
        self.assertIn("tests", roots)

    def test_custom_roots_are_trimmed(self):
        self.assertEqual(
            agent_write_roots({"AGENT_WRITE_ALLOWLIST": "a, b , ,c"}),
            frozenset({"a", "b", "c"}),
        )


class LspBinariesTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(lsp_binaries({}), ("clangd", "pylsp", 15))

    def test_overrides(self):
        env = {"AGENT_CLANGD_BIN": "c", "AGENT_PYLSP_BIN": "p", "AGENT_LSP_TIMEOUT": "30"}
        self.assertEqual(lsp_binaries(env), ("c", "p", 30))

    def test_invalid_timeout_falls_back(self):
        self.assertEqual(lsp_binaries({"AGENT_LSP_TIMEOUT": "not-int"})[2], 15)


class StartupEnvironmentBootstrapTests(unittest.TestCase):
    """The process-wide bootstrap that used to be inlined in ``legacy/config.py``.

    ADR 0001 moved the ``.env`` parser, the library-default env keys and the
    warning filters into ``settings`` so the legacy shim is no longer a second
    environment owner. These tests pin each of those behaviours.
    """

    def test_vision_llm_defaults_on(self):
        self.assertTrue(vision_llm_enabled({}))

    def test_vision_llm_parses_every_truthy_spelling(self):
        for value in ("1", "true", "TRUE", " Yes ", "on"):
            self.assertTrue(vision_llm_enabled({"AI_ENABLE_VISION_LLM": value}), value)

    def test_vision_llm_rejects_every_other_value(self):
        for value in ("0", "no", "off", "", "maybe"):
            self.assertFalse(vision_llm_enabled({"AI_ENABLE_VISION_LLM": value}), value)

    def test_load_local_dotenv_parses_keys_and_ignores_junk(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, ".env").write_text(
                "# a comment\n"
                "AI_DOTENV_A=value_a\n"
                "AI_DOTENV_B='quoted'\n"
                "line without an equals sign\n"
                "=missing_key\n"
                "  AI_DOTENV_C = spaced  \n",
                encoding="utf-8",
            )
            with mock.patch.dict("os.environ", {}, clear=False):
                load_local_dotenv(tmp)
                self.assertEqual(os.environ["AI_DOTENV_A"], "value_a")
                self.assertEqual(os.environ["AI_DOTENV_B"], "quoted")
                self.assertEqual(os.environ["AI_DOTENV_C"], "spaced")
                self.assertNotIn("missing_key", os.environ)

    def test_load_local_dotenv_never_overwrites_existing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, ".env").write_text("AI_DOTENV_KEEP=from_file\n", encoding="utf-8")
            with mock.patch.dict("os.environ", {"AI_DOTENV_KEEP": "preset"}):
                load_local_dotenv(tmp)
                self.assertEqual(os.environ["AI_DOTENV_KEEP"], "preset")

    def test_load_local_dotenv_treats_a_missing_file_as_a_no_op(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict("os.environ", {}, clear=False):
                # Must not raise: the .env file is a local convenience, not a
                # required input.
                load_local_dotenv(Path(tmp) / "nope")
                self.assertNotIn("AI_DOTENV_ABSENT", os.environ)

    def test_startup_defaults_apply_the_library_quieting_keys(self):
        expected = {
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "TF_ENABLE_ONEDNN_OPTS": "0",
        }
        with mock.patch.dict("os.environ", {}, clear=True):
            apply_startup_environment_defaults(reload=True)
            for key, value in expected.items():
                self.assertEqual(os.environ[key], value)

    def test_startup_defaults_never_clobber_an_operator_override(self):
        with mock.patch.dict("os.environ", {"TF_CPP_MIN_LOG_LEVEL": "0"}):
            apply_startup_environment_defaults(reload=True)
            self.assertEqual(os.environ["TF_CPP_MIN_LOG_LEVEL"], "0")

    def test_startup_defaults_are_idempotent(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            apply_startup_environment_defaults(reload=True)
            os.environ["TOKENIZERS_PARALLELISM"] = "operator_value"
            apply_startup_environment_defaults()  # second call is a no-op
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "operator_value")


class BindAddressTests(unittest.TestCase):
    """``AGENT_HOST``/``AGENT_PORT`` decide where uvicorn listens.

    The container image sets ``AGENT_HOST=0.0.0.0``; the desktop keeps the
    loopback default, so exposing the socket has to stay an explicit choice.
    """

    def test_defaults_stay_loopback(self):
        self.assertEqual(agent_bind_host({}), DEFAULT_HOST)
        self.assertEqual(agent_bind_port({}), DEFAULT_PORT)

    def test_explicit_bind_is_honoured(self):
        self.assertEqual(agent_bind_host({"AGENT_HOST": "0.0.0.0"}), "0.0.0.0")
        self.assertEqual(agent_bind_port({"AGENT_PORT": "9000"}), 9000)

    def test_blank_or_invalid_values_fall_back(self):
        self.assertEqual(agent_bind_host({"AGENT_HOST": "   "}), DEFAULT_HOST)
        self.assertEqual(agent_bind_port({"AGENT_PORT": "not-a-port"}), DEFAULT_PORT)
        self.assertEqual(agent_bind_port({"AGENT_PORT": "70000"}), DEFAULT_PORT)
        self.assertEqual(agent_bind_port({"AGENT_PORT": "-1"}), DEFAULT_PORT)


class EnvironmentOwnerAccessorTests(unittest.TestCase):
    """Every knob a non-``settings`` module used to read itself (ADR 0014).

    ``security``, ``config.paths`` and ``config.rag_config`` read
    ``os.environ`` directly; the accessors below are their only sanctioned
    source now, so their parsing semantics are pinned here.
    """

    def test_transport_tokens_strip_and_default_to_empty(self) -> None:
        tokens = transport_tokens({"AI_ADMIN_TOKEN": "  secret  ", "AI_A2A_TOKEN": "a2a"})
        self.assertEqual(tokens.admin, "secret")
        self.assertEqual(tokens.a2a, "a2a")
        self.assertEqual(tokens.agent, "")
        self.assertEqual(tokens.mcp, "")

    def test_a2a_outbound_token_is_distinct_with_single_token_fallback(self) -> None:
        self.assertEqual(
            a2a_outbound_token({
                "AI_A2A_TOKEN": " inbound ",
                "AI_A2A_OUTBOUND_TOKEN": " peer ",
            }),
            "peer",
        )
        self.assertEqual(a2a_outbound_token({"AI_A2A_TOKEN": " shared "}), "shared")
        self.assertEqual(a2a_outbound_token({}), "")

    def test_plaintext_a2a_transport_requires_an_explicit_override(self) -> None:
        self.assertFalse(a2a_allow_insecure_http({}))
        self.assertFalse(a2a_allow_insecure_http({"AI_A2A_ALLOW_INSECURE_HTTP": "0"}))
        self.assertTrue(a2a_allow_insecure_http({"AI_A2A_ALLOW_INSECURE_HTTP": "true"}))

    def test_a2a_tenants_parses_the_json_mapping(self) -> None:
        self.assertEqual(
            a2a_tenants({"AI_A2A_TENANTS": '{"tok-a": "alpha", "tok-b": "beta"}'}),
            {"tok-a": "alpha", "tok-b": "beta"},
        )

    def test_a2a_tenants_fails_closed_on_bad_input(self) -> None:
        for raw in ("", "not-json", '["tok-a"]', '{"": "alpha"}', '{"tok": ""}'):
            with self.subTest(raw=raw):
                self.assertEqual(a2a_tenants({"AI_A2A_TENANTS": raw}), {})

    def test_a2a_max_subscribers_has_a_safe_default(self) -> None:
        self.assertEqual(a2a_max_subscribers({}), 32)
        self.assertEqual(a2a_max_subscribers({"AI_A2A_MAX_SUBSCRIBERS": " 8 "}), 8)
        for raw in ("nope", "0", "-3"):
            with self.subTest(raw=raw):
                self.assertEqual(a2a_max_subscribers({"AI_A2A_MAX_SUBSCRIBERS": raw}), 32)

    def test_task_retention_days_defaults_and_allows_disabling(self) -> None:
        self.assertEqual(task_retention_days({}), 30)
        self.assertEqual(task_retention_days({"AI_TASK_RETENTION_DAYS": " 7 "}), 7)
        self.assertEqual(task_retention_days({"AI_TASK_RETENTION_DAYS": "0"}), 0)
        for raw in ("nope", "-1"):
            with self.subTest(raw=raw):
                self.assertEqual(task_retention_days({"AI_TASK_RETENTION_DAYS": raw}), 30)

    def test_rag_enabled_parses_the_documented_values(self) -> None:
        for raw, expected in (("1", True), ("true", True), ("OFF", False), ("0", False)):
            with self.subTest(raw=raw):
                self.assertEqual(rag_enabled({"AI_ENABLE_RAG": raw}), expected)
        self.assertTrue(rag_enabled({}))

    def test_app_data_dir_defaults_to_empty(self) -> None:
        self.assertEqual(app_data_dir({"APP_DATA_DIR": " D:/data "}), "D:/data")
        self.assertEqual(app_data_dir({}), "")

    def test_max_request_bytes_defaults_to_two_mib(self) -> None:
        self.assertEqual(max_request_bytes({}), 2_097_152)
        self.assertEqual(max_request_bytes({"AGENT_MAX_REQUEST_BYTES": "1024"}), 1024)

    def test_utf8_default_is_routed_through_settings(self) -> None:
        """The one sanctioned ``PYTHONUTF8`` writer (config.logging, the Qt
        process manager) must not assign ``os.environ`` itself."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYTHONUTF8", None)
            apply_utf8_environment_default()
            self.assertEqual(os.environ["PYTHONUTF8"], "1")


if __name__ == "__main__":
    unittest.main()

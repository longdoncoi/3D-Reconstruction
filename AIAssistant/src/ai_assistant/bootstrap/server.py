"""FastAPI router and entry point for the 3D-Reconstruction AI server.

This file is the composition root (bootstrap) that wires together all
HTTP adapters, modules, and services. Business logic lives in sub-modules:

  - /admin/*            → src/ai_assistant/adapters/http/admin_routes.py
  - /v1/chat/*          → src/ai_assistant/adapters/http/chat_routes.py
  - /health, /metrics   → src/ai_assistant/adapters/http/health_routes.py
  - /v1/agent/*         → src/ai_assistant/adapters/http/agent_routes.py (injected AgentService)
  - /a2a/*              → src/ai_assistant/adapters/a2a_router.py
  - /mcp                → src/ai_assistant/adapters/mcp.py (mounted behind the
                          MCP transport guard, least-privilege principal)

Composition is explicit and lazy. Importing this module only defines it — no
log file is opened, no config is read, no ``FastAPI`` app is built and asyncio
is left alone, and no third-party framework is imported: FastAPI, LangGraph, llama.cpp and the MCP SDK all load inside :func:`compose()` (or the helper that needs them), so importing this module pulls only the standard library, ``ai_assistant.settings`` and the three stdlib-only split modules (``bootstrap.cli``, ``bootstrap.lifecycle``, ``bootstrap.platform_patch``). The whole object graph (logging, model registry, tool catalog,
container, services, app, routers) is built once by :func:`compose`, which
runs on first access of a composed name (module ``__getattr__``), from
``main()``/``bootstrap_runtime()``, or when called directly.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Ensure package root is on path before any ai_assistant import. Both inserts
# fire only when the file is launched from a source tree without PYTHONPATH;
# every in-process import (the test suite included) already carries both
# dirs, so the branches are unreachable here — declared exclusions, not
# unmeasured code.
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[3])
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)  # pragma: no cover - source-launch bootstrap
_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)  # pragma: no cover - source-launch bootstrap

# Absolute imports, not relative: ``python src/ai_assistant/bootstrap/server.py``
# runs this file as ``__main__`` with no package context, and that documented
# entry point must keep working. The three sibling modules are stdlib-only at
# top level, so the import-time contract (stdlib + settings) still holds.
from ai_assistant.bootstrap.cli import main, stop_server_when_requested
from ai_assistant.bootstrap.lifecycle import lifespan
from ai_assistant.bootstrap.platform_patch import patch_proactor_transport
from ai_assistant.bootstrap.platform_patch import (
    silence_connection_reset as _silence_connection_reset,
)

# ``as`` the same name: an explicit re-export, so mypy's no-implicit-reexport
# lets the split modules read the process-wide binding through this module —
# the single patch point the lifespan/entry-point tests use.
from ai_assistant.settings import (
    a2a_allow_insecure_http,
    a2a_outbound_token,
    apply_startup_environment_defaults,
    load_agent_runtime_settings,
    load_local_dotenv,
    settings_config_dir,
    vision_llm_enabled,
)
from ai_assistant.settings import (
    agent_bind_host as agent_bind_host,
)
from ai_assistant.settings import (
    agent_bind_port as agent_bind_port,
)
from ai_assistant.settings import (
    task_retention_days as task_retention_days,
)

#: The graceful-stop watcher is defined with the entry point; the composition
#: root keeps the historical name (and arms it with the process-wide shutdown
#: event) because that is the module the entry point and the tests import.
_stop_server_when_requested = stop_server_when_requested

if TYPE_CHECKING:
    from fastapi import FastAPI

    from ai_assistant.adapters.http.agent_routes import AgentStreamWorkerTracker
    from ai_assistant.adapters.http.security import TransportPolicy
    from ai_assistant.adapters.mcp import McpToolServer
    from ai_assistant.agents.service import AgentService
    from ai_assistant.bootstrap.container import PlatformContainer
    from ai_assistant.bootstrap.modules import RuntimeModules
    from ai_assistant.config import AppPaths, ModelRegistry, RAGSettings
    from ai_assistant.tools import ToolRegistry

# The composition root owns the process environment (ADR 0001): ``compose()``
# merges ``.env`` and applies the library-quieting defaults *before* importing
# the A2A/transport modules that snapshot their settings. Importing this module
# therefore still reads no configuration.


def _ensure_package_root_on_path(package_root: str) -> None:
    """Make ``python bootstrap/server.py`` work from any working directory."""
    if package_root not in sys.path:
        sys.path.insert(0, package_root)


def _patch_proactor_transport() -> None:
    """Install the Windows proactor pipe-reset shim (no-op on POSIX).

    The shim itself lives in :mod:`ai_assistant.bootstrap.platform_patch`; this
    wrapper keeps the single decision point in the composition root (which
    platform, which silencer), so the tests can patch either input and drive
    the real branch.
    """
    patch_proactor_transport(platform=sys.platform, silence=_silence_connection_reset)


_ensure_package_root_on_path(str(Path(__file__).resolve().parents[2]))

# ── Canonical module-level state (replaces legacy config import) ───────────

_SERVER_START_TIME = time.monotonic()
BASE_DIR = str(Path(__file__).resolve().parents[2])
# ``BASE_DIR`` (…/AIAssistant/src) is the data/model root the legacy resolvers
# expect. The *tracked* deployment assets — ``config/*.toml`` and the ``logs/``
# directory the Qt server manager tails — live one level up in the package
# root; reading them from ``src/`` silently found nothing.
PACKAGE_ROOT = Path(__file__).resolve().parents[3]


def _resolve_model_idx(argv: list[str], models: list[dict[str, Any]]) -> int:
    """Resolve ``-1``/``99999``/non-numeric model selectors to a safe index.

    Kept as a function (not an inline guard) so the clamping is exercised by a
    test instead of being excluded from coverage.
    """
    try:
        idx = int(argv[1]) if len(argv) > 1 else 0
    except (ValueError, IndexError):
        return 0
    if idx < 0 or idx >= len(models):
        return 0
    return idx


# The inference defaults live in ``ai_assistant.llm.defaults`` and load with
# the backend inside :func:`compose()` — never at import.


# ── Runtime module graph ──────────────────────────────────────────────────────
# The LLM/RAG handles and the chatbot-agent holder live on the single
# ``RuntimeModules`` instance compose() builds and injects into the tool
# catalog, the services and the routers (bootstrap.modules). No service
# locator remains: every consumer receives the handles it uses.
#
# This module is deliberately the *process-wide* composition root for the
# desktop server: ``_COMPOSED`` and the composed names below are its single
# instance (guarded by ``_COMPOSE_LOCK`` and built lazily). Running two
# servers in one process is not supported; an embedding host must compose in
# a separate process instead of importing this module twice.


# ── A2A discovery ─────────────────────────────────────────────────────────────
# The lifespan itself lives in ``bootstrap.lifecycle`` (it reads the composed
# platform/store through this module at call time); discovery stays here
# because it is the composition root's registry that answers it.
async def _discover_a2a_peers(registry: Any) -> None:
    """Populate the remote A2A registry from the deployment allowlist.

    Discovery is a startup concern, not an import concern: the blocking HTTP
    fetch runs in a worker thread. With no configured endpoints — the default
    — this is a no-op, so a stock desktop install never touches the network.
    """
    global logger

    import asyncio

    from ai_assistant.settings import a2a_trusted_endpoints

    endpoints = a2a_trusted_endpoints()
    if not endpoints:
        return
    discovered = await asyncio.to_thread(registry.discover, sorted(endpoints))
    logger.info("A2A discovery: %d/%d endpoint(s) reachable", len(discovered), len(endpoints))


# ── FastAPI Application ───────────────────────────────────────────────────────
# Built in compose(): create_app + transport policy + router mounting.


def _refresh_agent_routes() -> None:
    """Reset agent state and schema cache on reload without modifying route table."""
    global agent_service, app

    compose()
    agent_service.reset_state()
    app.openapi_schema = None


def _register_optional_protocols(
    app: FastAPI,
    platform: PlatformContainer,
    mcp_server: McpToolServer,
    transport_policy: TransportPolicy,
    *,
    logger_instance: logging.Logger | None = None,
) -> None:
    """Wire the A2A and MCP surfaces according to the deployment profile.

    The remote-specialist resolver is injected into ``AgentService`` by
    :func:`compose`; this function only mounts the HTTP surface, so enabling or
    disabling A2A can never leave a stale process-wide lookup behind.
    """
    global logger

    from ai_assistant.adapters.a2a_router import build_a2a_router
    from ai_assistant.adapters.http.security import (
        mcp_exposed_without_token,
        mcp_guarded_app,
    )

    if platform.settings.enable_a2a:
        app.include_router(build_a2a_router(
            platform.tasks, "3D-Reconstruction AI Assistant", "3.0.0",
            policy=transport_policy,
            card_base_url=platform.settings.a2a_card_url,
        ))
    if platform.settings.enable_mcp and mcp_server.available:
        if mcp_exposed_without_token(agent_bind_host(), transport_policy):
            # Fail closed (ADR 0048): loopback is not authentication. The
            # surface stays unmounted until its owner supplies a token.
            active_logger = logger_instance if logger_instance is not None else logger
            active_logger.warning(
                "MCP endpoint disabled: AI_MCP_TOKEN is unset (bind host: %s)",
                agent_bind_host(),
            )
        else:
            mcp_server.register_plugin_tools(platform.plugins)
            app.mount("/mcp", mcp_guarded_app(mcp_server.asgi_app(), transport_policy))


def _build_supervisor_delegate(
    enable_a2a: bool, a2a_registry: Any, plugin_tools: frozenset[str],
) -> Any:
    """Bind this composition's A2A resolver and plugin row to ``delegate``.

    The helper exists so both branches are directly testable: the composition
    root no longer has an untested ``if enable_a2a`` arm.  The supervisor and
    ``functools`` are imported here, not at module import time, so importing
    ``bootstrap.server`` still pulls only the standard library and settings.
    """
    from functools import partial

    from ai_assistant.orchestration.supervisor import delegate as supervisor_delegate

    kwargs: dict[str, Any] = {"plugin_tools": plugin_tools}
    if enable_a2a:
        kwargs["remote_lookup"] = a2a_registry.resolve
    return partial(supervisor_delegate, **kwargs)


# ── Composition ───────────────────────────────────────────────────────────────
# The object graph is built here, exactly once, in dependency order.
# Importing this module only defines it: main(), bootstrap_runtime() and the
# first access of a composed name (module __getattr__ below) call compose().

# Type declarations for the names compose() binds. Annotations only — no name
# is bound at runtime, so attribute access before composition still falls
# through to __getattr__.
logger: logging.Logger
LOG_FILE_PATH: Path
_paths: AppPaths
_registry: ModelRegistry
MODELS: list[dict[str, Any]]
FALLBACK_TEXT_MODEL: dict[str, Any]
MODEL_IDX: int
active_model_desc: str
_rag_settings: RAGSettings
EMBED_MODEL_NAME: str
USE_VISION_LLM: bool
runtime_modules: RuntimeModules
_tool_registry: ToolRegistry
platform: PlatformContainer
agent_service: AgentService
mcp_server: McpToolServer
app: FastAPI
transport_policy: TransportPolicy
agent_stream_workers: AgentStreamWorkerTracker
#: The inbound Telegram long-poll worker (ADR 0066); ``None`` when Telegram is
#: disabled or unconfigured. The lifespan starts it and drains it on shutdown.
telegram_polling_worker: Any
#: The inbound Slack Socket Mode worker (ADR 0068); ``None`` when Slack
#: Socket Mode is disabled or unconfigured.
slack_socket_worker: Any
#: The sealed long-term memory store (ADR 0043); compose assigns ``None``
#: when memory is disabled, and the lifespan closes it on shutdown.
memory_store: Any
#: The checkpoint saver handle (ADR 0023). The handle owns the Postgres/Redis
#: context manager or the SQLite connection; ``agent_service`` receives only
#: ``handle.saver`` and the lifespan closes the handle on shutdown.
checkpointer_handle: Any

_COMPOSED = False
_COMPOSING = False
_COMPOSE_LOCK = threading.RLock()


@dataclass(slots=True)
class _CompositionAttempt:
    """Resources staged by one composition transaction.

    The object graph itself stays in local variables until ``compose()``
    commits it with one ``globals().update``.  Only resource owners are
    recorded here so a failure can close them without publishing a partial
    graph through the module namespace.
    """

    previous_log_handlers: tuple[logging.Handler, ...]
    platform: Any = None
    checkpoint: Any = None
    memory_store: Any = None
    stream_workers: Any = None
    polling_worker: Any = None
    slack_worker: Any = None

# The names compose() creates. Module __getattr__ composes on the first access
# of any of them, so ``server.app`` behaves exactly like an eager import while
# ``import server`` alone opens no log file, reads no config and builds no app.
_COMPOSED_NAMES = frozenset({
    "logger", "LOG_FILE_PATH", "_paths", "_registry", "MODELS",
    "FALLBACK_TEXT_MODEL", "MODEL_IDX", "active_model_desc", "_rag_settings",
    "EMBED_MODEL_NAME", "USE_VISION_LLM", "runtime_modules",
    "_tool_registry", "platform", "agent_service", "mcp_server",
    "app", "transport_policy", "memory_store", "checkpointer_handle",
    "agent_stream_workers", "telegram_polling_worker", "slack_socket_worker",
})


def _pending_actions_path() -> str:
    """Canonical on-disk location for pending approvals and UI actions.

    Where durable state lives is a composition-root decision (ADR 0003): the
    agent layer receives the file-backed store already pointed here and never
    names a path itself.
    """
    from ai_assistant.config.paths import get_paths

    paths = get_paths()
    data_root = paths.data_dir if paths.data_dir.name == "AIAssistant" else paths.data_dir / "AIAssistant"
    return str(data_root / "pending_agent_actions.json")


def _memory_store_path() -> str:
    """Canonical on-disk location of the long-term memory store (ADR 0043).

    Same rule as the pending-action file: the path is a composition-root
    decision, the agent layer only ever sees the injected port.
    """
    from ai_assistant.config.paths import get_paths
    from ai_assistant.settings import load_agent_runtime_settings

    paths = get_paths()
    configured = Path(load_agent_runtime_settings().memory_path)
    data_root = (
        paths.data_dir
        if paths.data_dir.name.casefold() == "aiassistant"
        else paths.data_dir / "AIAssistant"
    )
    if configured.is_absolute():
        resolved = configured
    else:
        parts = configured.parts
        if parts and parts[0].casefold() == "aiassistant":
            configured = Path(*parts[1:])
        resolved = data_root / configured
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return str(resolved)


def compose() -> None:
    """Build the object graph exactly once, in dependency order.

    Idempotent and transactional: one thread builds while every other caller
    waits on ``_COMPOSE_LOCK``. The graph is marked ready only after the last
    router is mounted. A failed build releases newly-created resources,
    restores the previous module state, and leaves the next access free to
    retry.
    """
    global _COMPOSED, _COMPOSING
    with _COMPOSE_LOCK:
        if _COMPOSED:
            return
        if _COMPOSING:
            msg = "Composition re-entered before the graph was ready"
            raise RuntimeError(msg)
        previous = {
            name: globals()[name]
            for name in _COMPOSED_NAMES
            if name in globals()
        }
        attempt = _CompositionAttempt(tuple(logging.getLogger().handlers))
        _COMPOSING = True
        try:
            composed_state = _compose_once(attempt)
        except BaseException:
            _rollback_failed_composition(previous, attempt)
            _COMPOSED = False
            raise
        else:
            # The graph is built entirely in local variables.  ``dict.update``
            # is the single publication point, so a direct module-attribute
            # reader can observe either the preceding complete graph or this
            # complete graph, never the middle of construction.
            if composed_state is not None:
                globals().update(composed_state)
            _COMPOSED = True
        finally:
            _COMPOSING = False


def _close_rollback_resource(resource: Any) -> None:
    """Best-effort close without hiding the composition error being handled."""
    if resource is None:
        return
    try:
        resource.close()
    except BaseException:
        logging.getLogger(__name__).exception("Composition rollback close failed")


def _restore_logging_handlers(previous: tuple[logging.Handler, ...]) -> None:
    """Remove handlers created by the failed attempt and restore outsiders."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler in previous:
            continue
        root.removeHandler(handler)
        if getattr(handler, "_ai_assistant_owned", False):
            try:
                handler.close()
            except BaseException:
                logging.getLogger(__name__).exception(
                    "Composition rollback logging close failed",
                )
    for handler in previous:
        if handler not in root.handlers:
            root.addHandler(handler)


def _rollback_failed_composition(
    previous: dict[str, Any],
    attempt: _CompositionAttempt | None = None,
) -> None:
    """Release this attempt's resources and restore the last complete graph."""
    current = globals()

    polling_worker = (
        attempt.polling_worker if attempt is not None else current.get("telegram_polling_worker")
    )
    if polling_worker is not previous.get("telegram_polling_worker"):
        _close_rollback_resource(polling_worker)

    slack_worker = (
        attempt.slack_worker if attempt is not None else current.get("slack_socket_worker")
    )
    if slack_worker is not previous.get("slack_socket_worker"):
        _close_rollback_resource(slack_worker)

    stream_workers = attempt.stream_workers if attempt is not None else current.get("agent_stream_workers")
    if stream_workers is not previous.get("agent_stream_workers"):
        _close_rollback_resource(stream_workers)

    current_platform = attempt.platform if attempt is not None else current.get("platform")
    if current_platform is not previous.get("platform") and current_platform is not None:
        _close_rollback_resource(getattr(current_platform, "tasks", None))
        _close_rollback_resource(getattr(current_platform, "tools", None))

    checkpoint = attempt.checkpoint if attempt is not None else current.get("checkpointer_handle")
    if checkpoint is not previous.get("checkpointer_handle"):
        _close_rollback_resource(checkpoint)
    long_term_memory = attempt.memory_store if attempt is not None else current.get("memory_store")
    if long_term_memory is not previous.get("memory_store"):
        _close_rollback_resource(long_term_memory)

    if attempt is not None:
        _restore_logging_handlers(attempt.previous_log_handlers)

    for name in _COMPOSED_NAMES:
        if name in previous:
            current[name] = previous[name]
        else:
            current.pop(name, None)


def _create_web_search_client(settings: Any) -> Any | None:
    """Construct the outbound search client only when web search is enabled."""
    if not settings.enabled:
        return None
    from ai_assistant.adapters.web_search import HtmlWebSearchClient

    return HtmlWebSearchClient(settings)


def _create_telegram_notifier(settings: Any) -> Any | None:
    """Construct the Telegram notifier only when it is enabled and configured."""
    if not settings.configured:
        return None
    from ai_assistant.adapters.telegram import TelegramClient

    return TelegramClient(settings)


def _create_slack_notifier(settings: Any) -> Any | None:
    """Construct the Slack notifier only when it is enabled and configured."""
    if not settings.configured:
        return None
    from ai_assistant.adapters.slack import SlackClient

    return SlackClient(settings)


def _combine_notifiers(*notifiers: Any | None) -> Any | None:
    """Return the single active notifier, or fan out across multiple transports."""
    active = [notifier for notifier in notifiers if notifier is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    from ai_assistant.agents.notifications import CompositeNotifier

    return CompositeNotifier(active)


def _create_telegram_polling_worker(
    settings: Any, client: Any, agent_service: Any,
) -> Any | None:
    """Construct the inbound Telegram worker only when both sides are wired.

    The worker shares the configured :class:`TelegramClient` for replies and
    routes accepted messages through the same :class:`AgentService` as every
    other entry point, on a stable per-chat session id (ADR 0066).
    """
    if not settings.configured or client is None:
        return None
    from ai_assistant.adapters.telegram import TelegramPollingWorker, TelegramUpdatePoller
    from ai_assistant.agents.telegram_chat import TelegramChatHandler

    return TelegramPollingWorker(
        TelegramUpdatePoller(settings),
        client.send_message,
        TelegramChatHandler(agent_service),
    )


def _create_slack_socket_worker(
    settings: Any, client: Any, agent_service: Any,
) -> Any | None:
    """Construct the inbound Slack Socket Mode worker when both sides are wired."""
    if not settings.socket_mode_configured or client is None:
        return None
    from ai_assistant.adapters.slack_socket import SlackSocketWorker
    from ai_assistant.agents.slack_chat import SlackChatHandler

    return SlackSocketWorker(
        settings,
        client.send_message,
        SlackChatHandler(agent_service),
    )


def _compose_once(attempt: _CompositionAttempt) -> dict[str, Any]:
    """Build the graph; :func:`compose` owns commit and failure rollback."""
    with _COMPOSE_LOCK:
        # Environment first (ADR 0001): the modules imported below snapshot
        # A2A/transport settings at import time, so ``.env`` must be merged
        # before the first of those imports.
        load_local_dotenv(PACKAGE_ROOT)
        apply_startup_environment_defaults()

        # Heavy imports live here — not at module top — so importing this
        # module pulls no third-party framework (ADR 0022). ``settings`` is
        # the only ai_assistant module imported at top level: it owns the
        # process environment and is pure standard library.
        from ai_assistant.adapters.a2a_protocol import A2ARouter, RemoteAgentRegistry
        from ai_assistant.adapters.http import (
            build_admin_router,
            build_agent_router,
            build_chat_router,
            build_health_router,
        )
        from ai_assistant.adapters.http.agent_routes import AgentStreamWorkerTracker
        from ai_assistant.adapters.http.security import TransportPolicy
        from ai_assistant.adapters.mcp import McpToolServer
        from ai_assistant.adapters.orchestration import LangGraphAgentOrchestrator
        from ai_assistant.adapters.persistence.checkpointing import build_checkpointer
        from ai_assistant.adapters.persistence.pending_store import PendingActionStore
        from ai_assistant.adapters.persistence.storage_crypto import load_storage_cipher
        from ai_assistant.agents.service import AgentService
        from ai_assistant.application.agent_runs import AgentRunService
        from ai_assistant.bootstrap.app_factory import create_app
        from ai_assistant.bootstrap.container import build_container, merge_plugin_tools
        from ai_assistant.bootstrap.modules import (
            LlmModule,
            RagModule,
            RuntimeModules,
            attachment_unsealer,
        )
        from ai_assistant.config import (
            RAGSettings,
            load_model_registry,
            resolve_paths,
            setup_logging,
        )
        from ai_assistant.llm.defaults import CHARS_PER_TOKEN, LLM_N_CTX
        from ai_assistant.llm.prompts import DefaultPromptBuilder
        from ai_assistant.settings import (
            slack_settings,
            telegram_settings,
            web_search_settings,
        )
        from ai_assistant.tools import action_manifest
        from ai_assistant.tools.factory import create_tool_registry

        # Paths and logging first: honoring APP_DATA_DIR here ensures Docker
        # read-only root and Qt installed bundles write logs into the same
        # writable root as memory/task stores.
        _paths = resolve_paths(PACKAGE_ROOT)
        logger, log_file_path = setup_logging(str(_paths.logs_dir))
        _patch_proactor_transport()

        # Model registry → model list, selector index and RAG settings.
        _registry = load_model_registry(settings_config_dir())
        models = [
            {
                "repo_id": m.repo_id,
                "filename": m.filename,
                "desc": m.desc,
                **({"is_vision": m.is_vision} if m.is_vision else {}),
                **({"mmproj_repo_id": m.mmproj_repo_id} if m.mmproj_repo_id else {}),
                **({"mmproj_filename": m.mmproj_filename} if m.mmproj_filename else {}),
            }
            for m in _registry.models
        ]
        fallback_text_model = {
            "repo_id": _registry.fallback.repo_id,
            "filename": _registry.fallback.filename,
            "desc": _registry.fallback.desc,
        }
        model_idx = _resolve_model_idx(sys.argv, models)
        active_model_desc = str(models[model_idx]["desc"])
        _rag_settings = RAGSettings.from_env_and_dict({})
        embed_model_name = _rag_settings.embed_model_name
        # Vision path for the local model. A deployment toggle (ADR 0001: env
        # is read through a settings accessor), not a constant — hard-coding
        # ``False`` silently disabled the vision branch while
        # ``vision_llm_enabled()`` reported the operator's choice.
        use_vision_llm = vision_llm_enabled()

        # At-rest key loading is fail-closed: a malformed environment key, a
        # missing AI_STORAGE_KEY_FILE or an unreadable key file aborts compose
        # before any task/pending/cache adapter can open state it cannot
        # decrypt. It runs before the runtime modules are built because the
        # RAG module seals the cache with the same key.
        storage_cipher = load_storage_cipher()

        # Runtime module graph: instance-based handles owned here and injected
        # into the tool catalog, the services and the routers. The model wiring
        # context is captured on the LLM instance, so nothing has to read a
        # module global later (admin reload included).
        # The prompt builder is a separate collaborator from the LLM
        # runtime handle: the chatbot specialist needs both, and the chat
        # route broke when the two were still one object (ADR 0029).
        # ``unseal`` opens a chat attachment that was sealed at rest by the
        # Qt client with the same platform key (ADR 0031).
        _unseal_attachment = attachment_unsealer(storage_cipher)

        ws_settings = web_search_settings()
        web_search_client = _create_web_search_client(ws_settings)
        telegram_settings_value = telegram_settings()
        telegram_notifier = _create_telegram_notifier(telegram_settings_value)
        slack_settings_value = slack_settings()
        slack_notifier = _create_slack_notifier(slack_settings_value)
        from ai_assistant.adapters.promql import with_metrics

        agent_notifier = with_metrics(_combine_notifiers(telegram_notifier, slack_notifier), os.environ)
        runtime_modules = RuntimeModules(
            llm=LlmModule(
                registry=_registry,
                paths=_paths,
                model_idx=model_idx,
                use_vision_llm=use_vision_llm,
            ),
            rag=RagModule(cipher=storage_cipher),
            prompt_builder=DefaultPromptBuilder(
                chars_per_token=CHARS_PER_TOKEN,
                unseal=_unseal_attachment,
            ),
            web_search=web_search_client,
        )

        # The composition root owns the single tool catalog, coordinator and
        # agent service. The shared tool gateway, LangGraph checkpointer and
        # A2A transport are injected explicitly, so no module-level service
        # locator remains.
        _tool_registry = create_tool_registry(
            rag_context=runtime_modules.rag,
            web_search=web_search_client,
            include_web_search=ws_settings.enabled,
        )
        platform = build_container(
            PACKAGE_ROOT,
            _tool_registry.get_all(),
            runtime_modules.execute_a2a_task,
            storage_cipher=storage_cipher,
        )
        attempt.platform = platform
        # Third-party plugins register into the same catalogue the agent sees.
        # The returned names form the live ``Specialist.PLUGIN`` row; without
        # this bridge a plugin tool was executable by a direct gateway caller
        # but invisible to routing and refused by ``authorise``.
        plugin_tools = merge_plugin_tools(_tool_registry, platform.plugins)
        # One registry instance owned by this composition root. The supervisor
        # gets a delegate bound to its resolver, and the A2A router gets the
        # same instance — no process-wide lookup that a second composition
        # (tests, embedded hosts) could observe or overwrite.
        from functools import partial

        from ai_assistant.domain.specialists import Specialist
        from ai_assistant.orchestration.supervisor import ALLOWED_TOOLS
        from ai_assistant.orchestration.supervisor import authorise as supervisor_authorise

        outbound_a2a_token = a2a_outbound_token()
        allow_insecure_a2a = a2a_allow_insecure_http()
        a2a_registry = RemoteAgentRegistry(
            bearer_token=outbound_a2a_token,
            allow_insecure_http=allow_insecure_a2a,
        )
        # Always inject the bound delegate: with neither A2A nor plugin tools
        # it behaves exactly like the module default, and composition no
        # longer has a second (None) shape for the graph to reason about.
        delegate_fn = _build_supervisor_delegate(
            platform.settings.enable_a2a, a2a_registry, plugin_tools,
        )
        authorise_fn = (
            partial(
                supervisor_authorise,
                allowed_tools={**ALLOWED_TOOLS, Specialist.PLUGIN: plugin_tools},
            )
            if plugin_tools else None
        )
        from ai_assistant.adapters.persistence.memory_store import MemoryStore
        from ai_assistant.agents.short_term_memory import BoundedShortTermMemory
        from ai_assistant.application.memory import MemoryService
        from ai_assistant.domain.memory import DEFAULT_MEMORY_OWNER

        # Short-term memory (ADR 0043): the composition root is the only place
        # that decides whether the buffer exists — ``AGENT_MEMORY_ENABLED=0``
        # leaves the facade with ``None``, i.e. the original "client ships
        # everything" behaviour.
        runtime_settings = load_agent_runtime_settings()
        # Long-term memory (ADR 0043): same switch, same owner. The sealed
        # store is built here (never in the agent layer), pruned of expired
        # rows once at startup, and closed by the lifespan on shutdown.
        memory_store = (
            MemoryStore(_memory_store_path(), cipher=platform.storage_cipher)
            if runtime_settings.memory_enabled else None
        )
        attempt.memory_store = memory_store
        if memory_store is not None:
            memory_store.prune(
                runtime_settings.memory_retention_days,
                max_bytes=runtime_settings.memory_retention_max_mb * 1024 * 1024,
            )
        # The handle, not the bare saver, is the composition root's resource:
        # it keeps the Postgres/Redis context manager (or the SQLite
        # connection) alive and is closed by the lifespan. The agent layer
        # receives only the saver LangGraph compiles the graph with.
        checkpointer_handle = build_checkpointer(platform.storage_cipher)
        attempt.checkpoint = checkpointer_handle
        agent_service = AgentService(
            tool_gateway=platform.gateway,
            llm_runtime=runtime_modules.llm,
            tool_registry=_tool_registry,
            checkpointer=checkpointer_handle.saver,
            a2a_router=A2ARouter(
                registry=a2a_registry,
                bearer_token=outbound_a2a_token,
                allow_insecure_http=allow_insecure_a2a,
            ),
            task_coordinator=platform.coordinator,
            pending_actions=PendingActionStore(
                _pending_actions_path(), cipher=platform.storage_cipher,
            ),
            max_concurrent_runs=runtime_settings.max_concurrent_runs,
            short_term_memory=(
                BoundedShortTermMemory(max_messages=runtime_settings.memory_stm_max_messages)
                if runtime_settings.memory_enabled else None
            ),
            memory_service=MemoryService(
                memory_store,
                # The local desktop composition is the default namespace; an
                # A2A run overrides it per call with the task's tenant.
                owner=DEFAULT_MEMORY_OWNER,
                top_k=runtime_settings.memory_ltm_top_k,
                retention_days=runtime_settings.memory_retention_days,
                retention_max_bytes=runtime_settings.memory_retention_max_mb * 1024 * 1024,
            ),
            parallel_max=runtime_settings.parallel_max,
            delegate_fn=delegate_fn,
            authorise_delegation_fn=authorise_fn,
            notifier=agent_notifier,
        )
        telegram_polling_worker = _create_telegram_polling_worker(
            telegram_settings_value, telegram_notifier, agent_service,
        )
        attempt.polling_worker = telegram_polling_worker
        slack_socket_worker = _create_slack_socket_worker(
            slack_settings_value, slack_notifier, agent_service,
        )
        attempt.slack_worker = slack_socket_worker
        # The MCP adapter owns one server instance bound to the shared gateway;
        # ``mcp_server`` is what the admin routes import (the old
        # ``legacy.mcp_server`` re-export shim was deleted with legacy).
        mcp_server = McpToolServer(platform.gateway)
        # Bound late on the graph: the A2A executor (already handed to the
        # container above) reads ``agent_run_service`` per call, which closes
        # the container ↔ agent-service construction cycle without a
        # module-global service.
        runtime_modules.agent_run_service = AgentRunService(
            capability_scopes=platform.settings.capability_scopes,
            orchestrator=LangGraphAgentOrchestrator(
                execute=agent_service.execute,
                approve=agent_service.approve,
                ui_action_result=agent_service.ui_action_result,
            ),
        )

        # FastAPI application: transport trust policy (ADR 0008) plus every
        # HTTP surface, mounted once, sharing one parsed policy object so
        # loopback/origin/token enforcement cannot drift between adapters.
        app = create_app(platform.settings, lifespan)
        # Lifespan discovery reads the registry from the app state: the app is
        # the object FastAPI hands back to its own lifespan, so no module-level
        # handle is needed.
        app.state.a2a_registry = a2a_registry
        transport_policy = TransportPolicy.from_env(
            allowed_origins=platform.settings.allowed_origins,
            allow_remote_a2a=platform.settings.allow_remote_a2a,
        )
        agent_stream_workers = AgentStreamWorkerTracker()
        attempt.stream_workers = agent_stream_workers
        app.include_router(build_health_router(
            llm_module=runtime_modules.llm,
            rag_module=runtime_modules.rag,
            platform=platform,
            server_start_time=_SERVER_START_TIME,
            embed_model_name=embed_model_name,
            chars_per_token=CHARS_PER_TOKEN,
            model_idx=model_idx,
            app=app,
            policy=transport_policy,
        ))
        app.include_router(build_chat_router(
            llm_module=runtime_modules.llm,
            rag_module=runtime_modules.rag,
            get_chatbot_agent=runtime_modules.chatbot_agent.get,
            llm_n_ctx=LLM_N_CTX,
            logger=logger,
            policy=transport_policy,
            unseal=_unseal_attachment,
        ))
        app.include_router(build_admin_router(
            llm_module=runtime_modules.llm,
            rag_module=runtime_modules.rag,
            action_manifest_module=action_manifest,
            reset_agent_state_fn=agent_service.reset_state,
            models=models,
            model_idx=model_idx,
            refresh_agent_routes_fn=_refresh_agent_routes,
            rebuild_chatbot_agent_fn=runtime_modules.chatbot_agent.rebuild,
            logger=logger,
            request_shutdown=runtime_modules.request_shutdown,
            policy=transport_policy,
        ))
        app.include_router(build_agent_router(
            agent_service,
            policy=transport_policy,
            worker_tracker=agent_stream_workers,
        ))
        _register_optional_protocols(
            app,
            platform,
            mcp_server,
            transport_policy,
            logger_instance=logger,
        )
        local_state = locals()
        composed_state = {
            name: local_state[name]
            for name in _COMPOSED_NAMES
            if name in local_state
        }
        composed_state.update({
            "LOG_FILE_PATH": log_file_path,
            "MODELS": models,
            "FALLBACK_TEXT_MODEL": fallback_text_model,
            "MODEL_IDX": model_idx,
            "EMBED_MODEL_NAME": embed_model_name,
            "USE_VISION_LLM": use_vision_llm,
        })
        return composed_state


def __getattr__(name: str) -> Any:
    """Compose on first access of a composed name (PEP 562).

    Only fires for names missing from the module dict: a composed name before
    composition (build the graph, then return it), or a genuinely unknown
    attribute (``AttributeError``, as if there were no hook at all).
    """
    if name in _COMPOSED_NAMES:
        compose()
        return globals()[name]
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


# ── Runtime Bootstrap ─────────────────────────────────────────────────────────
def bootstrap_runtime() -> None:
    """Initialize RAG and LLM once before Uvicorn accepts requests."""
    global logger, LOG_FILE_PATH, MODELS, MODEL_IDX, runtime_modules

    compose()
    from ai_assistant.config import safe_relpath

    logger.info(
        "Starting runtime | model index=%d | log=%s",
        MODEL_IDX, safe_relpath(LOG_FILE_PATH, PACKAGE_ROOT),
    )
    runtime_modules.rag.initialize_rag(
        enable_reranker=not MODELS[MODEL_IDX].get("is_vision", False),
    )
    # Startup performs a model swap too: the owner now refuses ``load_model``
    # outside the drain window, so bootstrap takes the same gate an admin
    # reload does instead of relying on there being no leases yet.
    with runtime_modules.llm.model_reload():
        runtime_modules.llm.load_model()
    if runtime_modules.llm.is_vision_model:
        runtime_modules.rag.release_embedding_for_vision()


if __name__ == "__main__":  # one-line interpreter guard (coverage exclude_also)
    main()

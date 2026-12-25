"""Lifecycle notification construction for agent runs (ADR 0065).

The agent layer decides *when* a run starts, runs, waits, completes, is
cancelled or fails. This collaborator turns those transitions into the domain
notification/alert value objects and hands them to an injected
:class:`~ai_assistant.ports.NotificationPort`. Delivery is contained: a
raising or failing port is logged and never changes the run's outcome.
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime

from ..domain.notifications import (
    AgentAlert,
    AgentNotification,
    AlertSeverity,
    NotificationStatus,
)
from ..domain.steps import has_step_type
from ..ports import LLMRuntime, NotificationPort

logger = logging.getLogger("ai_assistant.agents.notifications")

DEFAULT_AGENT_NAME = "AIAgent"

_STATUS_PROGRESS: dict[NotificationStatus, int] = {
    NotificationStatus.STARTED: 0,
    NotificationStatus.RUNNING: 25,
    NotificationStatus.WAITING: 50,
    NotificationStatus.PAUSED: 50,
    NotificationStatus.COMPLETED: 100,
    NotificationStatus.CANCELLED: 0,
}

_DEFAULT_SUMMARY: dict[NotificationStatus, str] = {
    NotificationStatus.STARTED: "Bắt đầu xử lý nhiệm vụ.",
    NotificationStatus.RUNNING: "Agent đang xử lý nhiệm vụ.",
    NotificationStatus.WAITING: "Agent đang chờ dữ liệu hoặc phê duyệt.",
    NotificationStatus.COMPLETED: "Đã hoàn thành nhiệm vụ.",
    NotificationStatus.PAUSED: "Nhiệm vụ đang tạm dừng.",
    NotificationStatus.CANCELLED: "Nhiệm vụ đã bị hủy.",
}

_OUTPUT_KEYS = ("path", "file", "output")
_TIMEOUT_ACTIONS = (
    "Kiểm tra llama-server.",
    "Kiểm tra CPU/RAM.",
    "Khởi động lại nhiệm vụ.",
)
_GENERIC_ACTIONS = (
    "Kiểm tra log hệ thống.",
    "Khởi động lại nhiệm vụ.",
)


def new_alert_id() -> str:
    """Return a fresh alert id in the ``ALT-XXXXXXXX`` contract format."""
    return f"ALT-{uuid.uuid4().hex[:8].upper()}"


def model_description(runtime: LLMRuntime | None) -> str:
    """Describe the loaded LLM for the notification ``Model`` field."""
    if runtime is None or runtime.llm is None:
        return "unknown"
    description = getattr(runtime.llm, "model_description", "")
    return str(description) if description else "unknown"


def classify_error(
    error: BaseException,
) -> tuple[str, AlertSeverity, str, tuple[str, ...]]:
    """Map an exception onto alert type, severity, component and advice."""
    if isinstance(error, TimeoutError) or "timeout" in str(error).lower():
        return ("MODEL_TIMEOUT", AlertSeverity.ERROR, "Local LLM", _TIMEOUT_ACTIONS)
    if isinstance(error, (ConnectionError, OSError)):
        return (
            "CONNECTION_ERROR",
            AlertSeverity.ERROR,
            "Runtime",
            ("Kiểm tra kết nối dịch vụ.", "Thử lại nhiệm vụ."),
        )
    return (
        type(error).__name__.upper(),
        AlertSeverity.ERROR,
        "Agent runtime",
        _GENERIC_ACTIONS,
    )


def _display_task(task: str) -> str:
    compact = " ".join(str(task).split())
    return compact[:160] or "N/A"


def _final_answer(steps: object) -> str:
    if not isinstance(steps, list):
        return ""
    for step in reversed(steps):
        if isinstance(step, dict) and has_step_type(step, "final_answer"):
            content = step.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


def _output_from_steps(steps: object) -> str:
    if not isinstance(steps, list):
        return "N/A"
    found: list[str] = []
    for step in steps:
        if not isinstance(step, dict) or not has_step_type(step, "tool_result"):
            continue
        result = step.get("result")
        if not isinstance(result, dict):
            continue
        for key in _OUTPUT_KEYS:
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                found.append(value.strip())
    return ", ".join(dict.fromkeys(found)) or "N/A"


class LifecycleNotifier:
    """Build domain events from run transitions and contain send failures."""

    def __init__(
        self,
        port: NotificationPort | None,
        *,
        model: str = "unknown",
        agent_name: str = DEFAULT_AGENT_NAME,
        clock: Callable[[], datetime] = datetime.now,
        alert_id_factory: Callable[[], str] = new_alert_id,
    ) -> None:
        self._port = port
        self._model = model or "unknown"
        self._agent_name = agent_name
        self._clock = clock
        self._alert_id_factory = alert_id_factory
        self._stream_text = ""

    def stream_delta(self, *, task_id: str, delta: str) -> None:
        """Accumulate and forward one LLM delta for live notification edits."""
        if self._port is None or not delta:
            return
        self._stream_text += delta
        try:
            self._port.stream(task_id, delta)
        except Exception:
            logger.warning("Agent stream notification failed", exc_info=True)

    def status(
        self,
        *,
        status: NotificationStatus,
        task_id: str,
        task: str,
        duration_seconds: float = 0.0,
        progress: int | None = None,
        output: str = "",
        summary: str = "",
    ) -> None:
        """Deliver one lifecycle status notification; never raise."""
        if status is NotificationStatus.STARTED:
            self._stream_text = ""
        if self._port is None:
            return
        notification = AgentNotification(
            task_id=task_id or "unknown",
            agent_name=self._agent_name,
            task_name=_display_task(task),
            status=status,
            duration=max(0.0, duration_seconds),
            timestamp=self._clock(),
            model=self._model,
            progress=_STATUS_PROGRESS[status] if progress is None else progress,
            output=output or "N/A",
            summary=summary or _DEFAULT_SUMMARY[status],
            stream_text=self._stream_text,
        )
        try:
            self._port.notify(notification)
        except Exception:
            logger.warning("Agent notification delivery failed", exc_info=True)

    def completed(
        self,
        *,
        task_id: str,
        task: str,
        duration_seconds: float,
        steps: object,
    ) -> None:
        """Deliver the terminal notification with summary and output paths."""
        summary = _final_answer(steps)[:500]
        self.status(
            status=NotificationStatus.RUNNING,
            task_id=task_id,
            task=task,
            duration_seconds=duration_seconds,
            progress=75,
        )
        self.status(
            status=NotificationStatus.COMPLETED,
            task_id=task_id,
            task=task,
            duration_seconds=duration_seconds,
            progress=100,
            output=_output_from_steps(steps),
            summary=summary,
        )

    def alert(
        self,
        *,
        task_id: str,
        error: BaseException,
        severity: AlertSeverity | None = None,
        error_type: str | None = None,
        component: str | None = None,
        retry_count: int = 0,
        retry_limit: int = 3,
        suggested_action: Sequence[str] | None = None,
        action_required: bool | None = None,
    ) -> None:
        """Deliver one incident alert with classified fields; never raise."""
        if self._port is None:
            return
        detected_type, detected_severity, detected_component, default_actions = (
            classify_error(error)
        )
        resolved_severity = detected_severity if severity is None else severity
        resolved_type = detected_type if error_type is None else error_type
        resolved_component = detected_component if component is None else component
        resolved_actions = (
            default_actions if suggested_action is None else tuple(suggested_action)
        )
        resolved_action_required = (
            resolved_severity in {AlertSeverity.ERROR, AlertSeverity.CRITICAL}
            if action_required is None
            else action_required
        )
        alert = AgentAlert(
            alert_id=self._alert_id_factory(),
            agent_name=self._agent_name,
            task_id=task_id or "unknown",
            severity=resolved_severity,
            error_type=resolved_type,
            error_message=str(error),
            component=resolved_component,
            retry_count=retry_count,
            timestamp=self._clock(),
            suggested_action=resolved_actions,
            action_required=resolved_action_required,
            retry_limit=retry_limit,
            stream_text=self._stream_text,
        )
        try:
            self._port.alert(alert)
        except Exception:
            logger.warning("Agent alert delivery failed", exc_info=True)


class CompositeNotifier:
    """Fan out notifications, alerts and streams to every configured port.

    Each target is invoked independently: a failing or raising transport is
    logged and never prevents delivery to the remaining targets.
    """

    def __init__(self, ports: Sequence[NotificationPort]) -> None:
        self._ports = tuple(ports)

    @property
    def ports(self) -> tuple[NotificationPort, ...]:
        """Configured notification ports in delivery order."""
        return self._ports

    def notify(self, notification: AgentNotification) -> bool:
        """Deliver one notification to every port without short-circuiting."""
        results = [
            self._deliver(port.notify, "notification", notification)
            for port in self._ports
        ]
        return bool(results) and all(results)

    def alert(self, alert: AgentAlert) -> bool:
        """Deliver one alert to every port without short-circuiting."""
        results = [
            self._deliver(port.alert, "alert", alert)
            for port in self._ports
        ]
        return bool(results) and all(results)

    def stream(self, task_id: str, delta: str) -> bool:
        """Deliver one stream delta to every port without short-circuiting."""
        results = [
            self._deliver(port.stream, "stream", task_id, delta)
            for port in self._ports
        ]
        return bool(results) and all(results)

    @staticmethod
    def _deliver(
        action: Callable[..., bool],
        kind: str,
        *args: object,
    ) -> bool:
        try:
            return bool(action(*args))
        except Exception:
            logger.warning("Agent %s delivery failed", kind, exc_info=True)
            return False


__all__ = [
    "DEFAULT_AGENT_NAME",
    "CompositeNotifier",
    "LifecycleNotifier",
    "classify_error",
    "model_description",
    "new_alert_id",
]

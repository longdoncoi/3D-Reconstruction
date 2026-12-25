"""Vietnamese notification and alert message contracts for AI Agent runs.

Domain-only value objects and pure formatters (ADR 0065). The Telegram adapter
and the lifecycle notifier share one exact message layout without either of
them depending on a transport framework.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M"
SEPARATOR = "━" * 20
#: Upper bound on streamed LLM text rendered inside one Telegram message.
STREAM_TEXT_LIMIT = 1200


class NotificationStatus(StrEnum):
    """Lifecycle states an AI Agent notification can report."""

    STARTED = "STARTED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"


class AlertSeverity(StrEnum):
    """Severity levels an AI Agent alert can report."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


_STATUS_TIME_LABEL: dict[NotificationStatus, str] = {
    NotificationStatus.STARTED: "Started",
    NotificationStatus.RUNNING: "Running",
    NotificationStatus.WAITING: "Waiting",
    NotificationStatus.COMPLETED: "Completed",
    NotificationStatus.PAUSED: "Paused",
    NotificationStatus.CANCELLED: "Cancelled",
}


@dataclass(frozen=True, slots=True)
class AgentNotification:
    """One AI Agent lifecycle notification."""

    task_id: str
    agent_name: str
    task_name: str
    status: NotificationStatus
    duration: float
    timestamp: datetime
    model: str
    progress: int
    output: str
    summary: str
    stream_text: str = ""


@dataclass(frozen=True, slots=True)
class AgentAlert:
    """One AI Agent incident alert."""

    alert_id: str
    agent_name: str
    task_id: str
    severity: AlertSeverity
    error_type: str
    error_message: str
    component: str
    retry_count: int
    timestamp: datetime
    suggested_action: Sequence[str]
    action_required: bool
    retry_limit: int = 3
    stream_text: str = ""


def format_stream_text(text: str) -> str:
    """Keep streamed model text bounded for in-place Telegram edits."""
    if len(text) <= STREAM_TEXT_LIMIT:
        return text
    return f"…{text[-STREAM_TEXT_LIMIT:]}"


def format_timestamp(value: datetime) -> str:
    """Render a timestamp in the ``%d/%m/%Y %H:%M`` contract format."""
    return value.strftime(TIMESTAMP_FORMAT)


def _has_output(output: str) -> bool:
    """True when a notification carries a real artifact/output value."""
    cleaned = output.strip()
    return bool(cleaned) and cleaned.upper() != "N/A"


def _notification_summary(notification: AgentNotification) -> str:
    """Merge live streamed text into ``Summary`` without a duplicate section."""
    stream_preview = format_stream_text(notification.stream_text)
    has_stream = bool(stream_preview.strip())
    if notification.status is NotificationStatus.COMPLETED:
        return notification.summary if notification.summary.strip() else stream_preview
    return stream_preview if has_stream else notification.summary


def format_notification(notification: AgentNotification) -> str:
    """Render one lifecycle notification in the exact Vietnamese template."""
    progress = max(0, min(100, notification.progress))
    lines = [
        "✅ AI AGENT NOTIFICATION",
        SEPARATOR,
        "",
        f"🆔 Task ID: {notification.task_id}",
        f"🤖 Agent: {notification.agent_name}",
        f"📋 Task: {notification.task_name}",
        "",
        f"📊 Status: {notification.status.value}",
        f"📈 Progress: {progress}%",
        "",
        f"🧠 Model: {notification.model}",
        f"⏱ Duration: {notification.duration:.1f}s",
        f"🕒 {_STATUS_TIME_LABEL[notification.status]}: "
        f"{format_timestamp(notification.timestamp)}",
    ]
    if _has_output(notification.output):
        lines.extend([
            "",
            "📁 Output:",
            notification.output,
        ])
    lines.extend([
        "",
        "📝 Summary:",
        _notification_summary(notification),
        "",
        SEPARATOR,
        "✅ No action required",
    ])
    return "\n".join(lines)


def format_alert(alert: AgentAlert) -> str:
    """Render one incident alert in the exact Vietnamese template."""
    numbered_actions = [
        f"{index}. {action}"
        for index, action in enumerate(alert.suggested_action, start=1)
    ]
    action_required = "YES" if alert.action_required else "NO"
    footer = (
        "⚠️ Manual intervention required"
        if alert.action_required
        else "✅ No action required"
    )
    lines = [
        "🚨 AGENT ALERT",
        SEPARATOR,
        "",
        f"🆔 Alert ID: {alert.alert_id}",
        f"🤖 Agent: {alert.agent_name}",
        f"🆔 Task ID: {alert.task_id}",
        "",
        f"🔥 Severity: {alert.severity.value}",
        "",
        f"❌ Error Type: {alert.error_type}",
        f"📍 Component: {alert.component}",
        "",
        "📝 Error Message:",
        alert.error_message,
        "",
        f"🔁 Retry Count: {alert.retry_count}/{alert.retry_limit}",
        f"🕒 Timestamp: {format_timestamp(alert.timestamp)}",
        "",
        "🔧 Suggested Action:",
        *numbered_actions,
        "",
        f"👤 Action Required: {action_required}",
    ]
    if alert.stream_text:
        lines.extend([
            "",
            "📡 Streaming:",
            format_stream_text(alert.stream_text),
        ])
    lines.extend([
        "",
        SEPARATOR,
        footer,
    ])
    return "\n".join(lines)


__all__ = [
    "SEPARATOR",
    "STREAM_TEXT_LIMIT",
    "TIMESTAMP_FORMAT",
    "AgentAlert",
    "AgentNotification",
    "AlertSeverity",
    "NotificationStatus",
    "format_alert",
    "format_notification",
    "format_stream_text",
    "format_timestamp",
]

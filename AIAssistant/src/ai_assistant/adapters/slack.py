"""Slack Web API adapter for AI Agent notifications and alerts (ADR 0067).

Standard-library ``urllib`` only, following the same boundary rules as the
Telegram adapter (ADR 0052/0065): an injectable opener, a bounded timeout, a
bounded response read, redirects disabled (the bearer token lives in the
Authorization header), contained delivery failures and secret redaction in logs.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request

from ai_assistant.adapters.http_policy import NotificationHttpClient
from ai_assistant.domain.notifications import (
    TABLE_HEADER,
    AgentAlert,
    AgentNotification,
    NotificationStatus,
    ServiceAlert,
    format_alert,
    format_notification,
    metric_rows,
)
from ai_assistant.domain.slack import SLACK_MAX_MESSAGE_LENGTH, split_slack_message
from ai_assistant.settings import SlackSettings

logger = logging.getLogger("ai_assistant.adapters.slack")

SLACK_API_BASE = "https://slack.com/api"
_MAX_RESPONSE_BYTES = 65_536
#: Stay well below Slack's Web API Tier 3 edit rate limit (~50 updates/minute).
_STREAM_EDIT_INTERVAL_SECONDS = 3.0
_MAX_RETRY_AFTER_SECONDS = 30.0
_DEFAULT_RETRY_AFTER_SECONDS = 1.0
_SIGNATURE_TOLERANCE_SECONDS = 300
_USER_AGENT = "3D-Reconstruction-AIAssistant/3.0"
_TERMINAL_STATUSES = frozenset({
    NotificationStatus.COMPLETED, NotificationStatus.CANCELLED,
})


def _redact(text: str, secrets: Sequence[str]) -> str:
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "***")
    return redacted


def escape_slack_text(text: str) -> str:
    """Escape Slack control characters so untrusted output cannot mention."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def verify_slack_signature(
    signing_secret: str,
    timestamp: str,
    body: bytes,
    signature: str,
    *,
    now: float | None = None,
    tolerance_seconds: int = _SIGNATURE_TOLERANCE_SECONDS,
) -> bool:
    """Verify a Slack Events API request signature using constant-time HMAC."""
    if not signing_secret or not timestamp or not signature:
        return False
    try:
        sent_at = int(timestamp)
    except ValueError:
        return False
    current = time.time() if now is None else now
    if abs(current - sent_at) > tolerance_seconds:
        return False
    base = f"v0:{timestamp}:".encode("utf-8") + body
    digest = hmac.new(
        signing_secret.encode("utf-8"), base, hashlib.sha256,
    ).hexdigest()
    expected = f"v0={digest}"
    return hmac.compare_digest(expected, signature)


@dataclass
class _TrackedSlackMessage:
    """One run's Slack notification message and its live preview state."""

    ts: str
    notification: AgentNotification
    stream_text: str
    last_edit_at: float
    recorded_at: float


class SlackClient(NotificationHttpClient):
    """Notification-port implementation backed by Slack's Web API.

    One run keeps one notification message: the first lifecycle update sends it
    via ``chat.postMessage`` and later lifecycle/stream updates edit that
    ``ts`` in place via ``chat.update``. Terminal updates and alerts release
    the tracked message so the next run starts a fresh one.
    """

    def __init__(
        self,
        settings: SlackSettings,
        open_request: Callable[..., Any] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = datetime.now,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        super().__init__(open_request, clock, wall_clock, sleep)
        self._tracked: dict[tuple[str, str], _TrackedSlackMessage] = {}
        self._delivered_slack_summary: dict[str, str] = {}

    def _target_channels(self, task_id: str) -> tuple[str, ...]:
        """Route ``slack:<configured_id>`` to that channel; broadcast otherwise."""
        channels = self._settings.channel_ids
        if not channels:
            return (self._settings.channel_id,)
        if task_id.startswith("slack:"):
            candidate = task_id.removeprefix("slack:")
            if candidate in channels:
                return (candidate,)
        return channels

    def _default_channel_id(self) -> str:
        channels = self._settings.channel_ids
        return channels[0] if channels else self._settings.channel_id

    def _secrets(self) -> tuple[str, ...]:
        return (
            self._settings.bot_token,
            self._settings.app_token,
            self._settings.signing_secret,
        )

    def notify(self, notification: AgentNotification) -> bool:
        """Deliver or edit one lifecycle notification for its target channel(s)."""
        results = [
            self._notify_channel(notification, channel_id)
            for channel_id in self._target_channels(notification.task_id)
        ]
        return all(results)

    def _notify_channel(
        self, notification: AgentNotification, channel_id: str,
    ) -> bool:
        key = (notification.task_id, channel_id)
        is_channel_run = notification.task_id == f"slack:{channel_id}"
        with self._lock:
            if notification.status is NotificationStatus.STARTED:
                self._tracked.pop(key, None)
                tracked = None
                if is_channel_run:
                    self._delivered_slack_summary.pop(channel_id, None)
            else:
                tracked = self._tracked.get(key)
                if (
                    notification.status is NotificationStatus.CANCELLED
                    and is_channel_run
                ):
                    self._delivered_slack_summary.pop(channel_id, None)
        if tracked is not None and not notification.stream_text and tracked.stream_text:
            notification = replace(notification, stream_text=tracked.stream_text)
        text = format_notification(notification)
        if tracked is None:
            return self._send_notification(notification, text, channel_id)
        return self._update_notification(notification, tracked, text, channel_id)

    def service_alert(self, alert: ServiceAlert) -> bool:
        """Use the relay's single destination without touching task tracking."""
        return self._send_alert(alert, self._settings.channel_id)

    def _send_alert(self, alert: ServiceAlert | AgentAlert, channel: str) -> bool:
        rows = metric_rows(alert)
        text = format_alert(alert)
        if rows:
            body = format_alert(alert, include_table=False)
            blocks: list[dict[str, Any]] = [
                {"type": "section", "text": {"type": "plain_text", "text": body[i:i + 2900]}}
                for i in range(0, len(body), 2900)
            ]
            blocks.append({
                "type": "table",
                "rows": [[{"type": "raw_text", "text": cell} for cell in row] for row in (TABLE_HEADER, *rows)],
                "column_settings": [{"is_wrapped": True}, {}, {}, {}, {"align": "center"}],
            })
            if self._call_api("chat.postMessage", {
                "channel": channel, "text": escape_slack_text(text), "mrkdwn": False, "blocks": blocks,
            }) is not None:
                return True
        return self._send_text(text, channel)

    def alert(self, alert: AgentAlert) -> bool:
        """Send one incident alert and release each target channel's card."""
        results = [
            self._alert_channel(alert, channel_id)
            for channel_id in self._target_channels(alert.task_id)
        ]
        return all(results)

    def _alert_channel(self, alert: AgentAlert, channel_id: str) -> bool:
        with self._lock:
            tracked = self._tracked.pop((alert.task_id, channel_id), None)
            if alert.task_id == f"slack:{channel_id}":
                self._delivered_slack_summary.pop(channel_id, None)
        if tracked is not None and not alert.stream_text and tracked.stream_text:
            alert = replace(alert, stream_text=tracked.stream_text)
        return self._send_alert(alert, channel_id)

    def stream(self, task_id: str, delta: str) -> bool:
        """Edit each target channel's notification message with streamed text."""
        if not delta:
            return True
        results = [
            result
            for channel_id in self._target_channels(task_id)
            if (result := self._stream_channel(task_id, delta, channel_id)) is not None
        ]
        return bool(results) and all(results)

    def _stream_channel(
        self, task_id: str, delta: str, channel_id: str,
    ) -> bool | None:
        key = (task_id, channel_id)
        with self._lock:
            tracked = self._tracked.get(key)
        if tracked is None:
            return None
        now = self._clock()
        with self._lock:
            rate_limited = now < self._rate_limited_until
        merged = tracked.stream_text + delta
        if (
            rate_limited
            or now - tracked.last_edit_at < _STREAM_EDIT_INTERVAL_SECONDS
        ):
            with self._lock:
                current = self._tracked.get(key)
                if current is not None:
                    current.stream_text = merged
            return True
        elapsed = max(0.0, now - tracked.recorded_at)
        preview = replace(
            tracked.notification,
            duration=tracked.notification.duration + elapsed,
            timestamp=self._wall_clock(),
            stream_text=merged,
        )
        edited = self._edit_text(
            tracked.ts, format_notification(preview), channel_id,
            wait_for_rate_limit=False,
        )
        with self._lock:
            current = self._tracked.get(key)
            if current is not None and current.ts == tracked.ts:
                current.stream_text = merged
                if edited:
                    current.notification = preview
                    current.last_edit_at = now
                    current.recorded_at = now
        return edited

    def send_message(
        self, text: str, channel_id: str | None = None,
    ) -> bool:
        """Send one reply to the target channel without duplicating its summary."""
        target = channel_id or self._default_channel_id()
        stripped = text.strip()
        with self._lock:
            delivered = self._delivered_slack_summary.pop(target, None)
        if delivered and stripped == delivered:
            return True
        chunks = split_slack_message(text)
        return all(self._send_text(chunk, target) for chunk in chunks)

    def _record_delivered_summary(
        self, notification: AgentNotification, channel_id: str,
    ) -> None:
        if (
            notification.status is NotificationStatus.COMPLETED
            and notification.task_id == f"slack:{channel_id}"
            and notification.summary.strip()
        ):
            self._delivered_slack_summary[channel_id] = notification.summary.strip()

    def _send_notification(
        self, notification: AgentNotification, text: str, channel_id: str,
    ) -> bool:
        payload = self._call_api("chat.postMessage", {
            "channel": channel_id,
            "text": escape_slack_text(text),
            "mrkdwn": False,
        })
        if payload is None:
            return False
        ts = self._message_ts(payload)
        if ts is not None and notification.status not in _TERMINAL_STATUSES:
            now = self._clock()
            with self._lock:
                self._tracked[(notification.task_id, channel_id)] = _TrackedSlackMessage(
                    ts=ts,
                    notification=notification,
                    stream_text=notification.stream_text,
                    last_edit_at=now,
                    recorded_at=now,
                )
        elif notification.status is NotificationStatus.COMPLETED:
            with self._lock:
                self._record_delivered_summary(notification, channel_id)
        return True

    def _update_notification(
        self,
        notification: AgentNotification,
        tracked: _TrackedSlackMessage,
        text: str,
        channel_id: str,
    ) -> bool:
        edited = self._edit_text(tracked.ts, text, channel_id)
        terminal = notification.status in _TERMINAL_STATUSES
        key = (notification.task_id, channel_id)
        with self._lock:
            if terminal:
                self._tracked.pop(key, None)
                if edited:
                    self._record_delivered_summary(notification, channel_id)
            elif edited:
                now = self._clock()
                self._tracked[key] = _TrackedSlackMessage(
                    ts=tracked.ts,
                    notification=notification,
                    stream_text=notification.stream_text,
                    last_edit_at=now,
                    recorded_at=now,
                )
        return edited

    @staticmethod
    def _message_ts(payload: dict[str, Any]) -> str | None:
        value = payload.get("ts")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _send_text(self, text: str, channel_id: str) -> bool:
        return self._call_api("chat.postMessage", {
            "channel": channel_id,
            "text": escape_slack_text(text),
            "mrkdwn": False,
        }) is not None

    def _edit_text(
        self,
        ts: str,
        text: str,
        channel_id: str,
        *,
        wait_for_rate_limit: bool = True,
    ) -> bool:
        return self._call_api("chat.update", {
            "channel": channel_id,
            "ts": ts,
            "text": escape_slack_text(text),
            "mrkdwn": False,
        }, wait_for_rate_limit=wait_for_rate_limit) is not None

    @classmethod
    def _retry_after_seconds(cls, error: HTTPError) -> float | None:
        """Read Slack's ``Retry-After`` delay; ``None`` for non-429 errors."""
        if error.code != 429:
            return None
        headers: Any = error.headers or {}
        seconds = cls._positive_seconds(headers.get("Retry-After"))
        if seconds is not None:
            return min(seconds, _MAX_RETRY_AFTER_SECONDS)
        return _DEFAULT_RETRY_AFTER_SECONDS

    def _call_api(
        self,
        method: str,
        fields: dict[str, Any],
        *,
        wait_for_rate_limit: bool = True,
    ) -> dict[str, Any] | None:
        settings = self._settings
        if not settings.configured:
            logger.info("Slack notification skipped: not configured")
            return None
        secrets = self._secrets()
        endpoint = f"{SLACK_API_BASE}/{method}"
        body = json.dumps(fields, ensure_ascii=False).encode("utf-8")
        delay = self._rate_limit_delay()
        if delay > 0.0:
            if not wait_for_rate_limit:
                return None
            self._sleep(delay)
        return self._send_with_retry(
            endpoint, body, secrets, wait_for_rate_limit=wait_for_rate_limit,
        )

    def _send_with_retry(
        self,
        endpoint: str,
        body: bytes,
        secrets: tuple[str, ...],
        *,
        wait_for_rate_limit: bool,
    ) -> dict[str, Any] | None:
        settings = self._settings
        retried = False
        while True:
            request = Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {settings.bot_token}",
                    "Content-Type": "application/json; charset=utf-8",
                    "User-Agent": _USER_AGENT,
                },
                method="POST",
            )
            try:
                with self._open(request, timeout=settings.timeout_seconds) as response:
                    payload = response.read(_MAX_RESPONSE_BYTES + 1)
            except HTTPError as error:
                retry_after = self._retry_after_seconds(error)
                if retry_after is None or not wait_for_rate_limit or retried:
                    if retry_after is not None:
                        self._defer_for_rate_limit(retry_after)
                    if retry_after is not None and not wait_for_rate_limit:
                        logger.info(
                            "Slack stream edit deferred by rate limit: retry after %ss",
                            retry_after,
                        )
                    else:
                        logger.warning(
                            "Slack notification failed: %s",
                            _redact(str(error), secrets),
                        )
                    return None
                self._defer_for_rate_limit(retry_after)
                logger.info("Slack rate limited; retrying after %ss", retry_after)
                self._sleep(retry_after)
                retried = True
                continue
            except Exception as error:
                logger.warning(
                    "Slack notification failed: %s", _redact(str(error), secrets),
                )
                return None
            if len(payload) > _MAX_RESPONSE_BYTES:
                logger.warning(
                    "Slack notification failed: response exceeded %d bytes",
                    _MAX_RESPONSE_BYTES,
                )
                return None
            return self._payload_accepted(payload, secrets)

    def _payload_accepted(
        self, payload: bytes, secrets: tuple[str, ...],
    ) -> dict[str, Any] | None:
        try:
            parsed = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError as error:
            logger.warning(
                "Slack notification failed: invalid JSON response: %s",
                _redact(str(error), secrets),
            )
            return None
        if isinstance(parsed, dict) and parsed.get("ok") is True:
            return parsed
        ok_value = parsed.get("ok") if isinstance(parsed, dict) else "non-object"
        error_code = parsed.get("error", "") if isinstance(parsed, dict) else ""
        logger.warning(
            "Slack notification rejected by API: ok=%s error=%s",
            ok_value, _redact(str(error_code), secrets),
        )
        return None


__all__ = [
    "SLACK_API_BASE",
    "SLACK_MAX_MESSAGE_LENGTH",
    "SlackClient",
    "escape_slack_text",
    "split_slack_message",
    "verify_slack_signature",
]

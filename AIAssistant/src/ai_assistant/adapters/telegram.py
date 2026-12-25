"""Telegram Bot API adapter for AI Agent notifications and alerts.

Standard-library ``urllib`` only, following the same boundary rules as the
outbound web-search adapter (ADR 0052/0065): an injectable opener, a bounded
timeout, a bounded response read, redirects disabled (the bot token lives in
the URL path), contained delivery failures and token redaction in logs.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ai_assistant.domain.notifications import (
    AgentAlert,
    AgentNotification,
    NotificationStatus,
    format_alert,
    format_notification,
)
from ai_assistant.domain.telegram import TelegramMessage, split_telegram_message
from ai_assistant.ports import TelegramMessageHandler
from ai_assistant.settings import TelegramSettings

logger = logging.getLogger("ai_assistant.adapters.telegram")

TELEGRAM_API_BASE = "https://api.telegram.org"
_MAX_RESPONSE_BYTES = 65_536
_MAX_INBOUND_RESPONSE_BYTES = 512 * 1024
_GET_UPDATES_TIMEOUT_SECONDS = 2
_GET_UPDATES_REQUEST_TIMEOUT_SECONDS = 3
_POLL_INTERVAL_SECONDS = 0.5
#: Telegram enforces ~20 edits/minute per chat; 1s sustained streaming hits 429.
_STREAM_EDIT_INTERVAL_SECONDS = 3.0
_MAX_RETRY_AFTER_SECONDS = 30.0
_DEFAULT_RETRY_AFTER_SECONDS = 1.0
_USER_AGENT = "3D-Reconstruction-AIAssistant/3.0"
_HANDLER_ERROR_REPLY = "Xin lỗi, tôi không thể xử lý tin nhắn này ngay lúc này."
_TERMINAL_STATUSES = frozenset({
    NotificationStatus.COMPLETED, NotificationStatus.CANCELLED,
})


class _NoRedirect(HTTPRedirectHandler):
    """Never forward the bot token to a redirect target."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str,
    ) -> None:
        return None


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***")


@dataclass
class _TrackedMessage:
    """One run's Telegram notification message and its live preview state."""

    message_id: int
    notification: AgentNotification
    stream_text: str
    last_edit_at: float
    recorded_at: float


class TelegramClient:
    """Notification-port implementation backed by Telegram's Bot API.

    One run keeps one notification message: the first lifecycle update sends it
    and later lifecycle/stream updates edit that message in place. Terminal
    updates and alerts release the tracked message so the next run starts a
    fresh one.
    """

    def __init__(
        self,
        settings: TelegramSettings,
        open_request: Callable[..., Any] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = datetime.now,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._open = open_request or build_opener(_NoRedirect()).open
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._tracked: dict[str, _TrackedMessage] = {}
        self._delivered_telegram_summary: str | None = None
        self._rate_limited_until = 0.0

    def notify(self, notification: AgentNotification) -> bool:
        """Deliver or edit one lifecycle notification for its run."""
        key = notification.task_id
        with self._lock:
            if notification.status is NotificationStatus.STARTED:
                self._tracked.pop(key, None)
                tracked = None
                if key.startswith("telegram:"):
                    self._delivered_telegram_summary = None
            else:
                tracked = self._tracked.get(key)
                if (
                    notification.status is NotificationStatus.CANCELLED
                    and key.startswith("telegram:")
                ):
                    self._delivered_telegram_summary = None
        if tracked is not None and not notification.stream_text and tracked.stream_text:
            notification = replace(notification, stream_text=tracked.stream_text)
        text = format_notification(notification)
        if tracked is None:
            return self._send_notification(notification, text)
        return self._update_notification(notification, tracked, text)

    def alert(self, alert: AgentAlert) -> bool:
        """Send one incident alert and release the run's notification message."""
        with self._lock:
            tracked = self._tracked.pop(alert.task_id, None)
            if alert.task_id.startswith("telegram:"):
                self._delivered_telegram_summary = None
        if tracked is not None and not alert.stream_text and tracked.stream_text:
            alert = replace(alert, stream_text=tracked.stream_text)
        return self._send_text(format_alert(alert))

    def stream(self, task_id: str, delta: str) -> bool:
        """Edit the run's notification message with bounded streamed text."""
        if not delta:
            return True
        with self._lock:
            tracked = self._tracked.get(task_id)
        if tracked is None:
            return False
        now = self._clock()
        with self._lock:
            rate_limited = now < self._rate_limited_until
        merged = tracked.stream_text + delta
        if (
            rate_limited
            or now - tracked.last_edit_at < _STREAM_EDIT_INTERVAL_SECONDS
        ):
            with self._lock:
                current = self._tracked.get(task_id)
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
            tracked.message_id, format_notification(preview),
            wait_for_rate_limit=False,
        )
        with self._lock:
            current = self._tracked.get(task_id)
            if current is not None and current.message_id == tracked.message_id:
                current.stream_text = merged
                if edited:
                    current.notification = preview
                    current.last_edit_at = now
                    current.recorded_at = now
        return edited

    def send_message(self, text: str) -> bool:
        """Send one chat reply, split into Telegram-sized chunks.

        When the run's completed notification card already delivered this
        exact answer verbatim in its ``Summary`` section, skip sending a
        duplicate follow-up message immediately below the card.
        """
        stripped = text.strip()
        with self._lock:
            delivered = self._delivered_telegram_summary
            self._delivered_telegram_summary = None
        if delivered and stripped == delivered:
            return True
        chunks = split_telegram_message(text)
        return all(self._send_text(chunk) for chunk in chunks)

    def _record_delivered_summary(self, notification: AgentNotification) -> None:
        if (
            notification.status is NotificationStatus.COMPLETED
            and notification.task_id.startswith("telegram:")
            and notification.summary.strip()
        ):
            self._delivered_telegram_summary = notification.summary.strip()

    def _send_notification(self, notification: AgentNotification, text: str) -> bool:
        payload = self._call_api("sendMessage", {
            "chat_id": self._settings.chat_id,
            "text": text,
        })
        if payload is None:
            return False
        message_id = self._message_id(payload)
        if message_id is not None and notification.status not in _TERMINAL_STATUSES:
            now = self._clock()
            with self._lock:
                self._tracked[notification.task_id] = _TrackedMessage(
                    message_id=message_id,
                    notification=notification,
                    stream_text=notification.stream_text,
                    last_edit_at=now,
                    recorded_at=now,
                )
        elif notification.status is NotificationStatus.COMPLETED:
            with self._lock:
                self._record_delivered_summary(notification)
        return True

    def _update_notification(
        self,
        notification: AgentNotification,
        tracked: _TrackedMessage,
        text: str,
    ) -> bool:
        edited = self._edit_text(tracked.message_id, text)
        terminal = notification.status in _TERMINAL_STATUSES
        with self._lock:
            if terminal:
                self._tracked.pop(notification.task_id, None)
                if edited:
                    self._record_delivered_summary(notification)
            elif edited:
                now = self._clock()
                self._tracked[notification.task_id] = _TrackedMessage(
                    message_id=tracked.message_id,
                    notification=notification,
                    stream_text=notification.stream_text,
                    last_edit_at=now,
                    recorded_at=now,
                )
        return edited

    @staticmethod
    def _message_id(payload: dict[str, Any]) -> int | None:
        result = payload.get("result")
        if not isinstance(result, dict):
            return None
        value = result.get("message_id")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def _send_text(self, text: str) -> bool:
        return self._call_api("sendMessage", {
            "chat_id": self._settings.chat_id,
            "text": text,
        }) is not None

    def _edit_text(
        self,
        message_id: int,
        text: str,
        *,
        wait_for_rate_limit: bool = True,
    ) -> bool:
        return self._call_api("editMessageText", {
            "chat_id": self._settings.chat_id,
            "message_id": str(message_id),
            "text": text,
        }, allow_not_modified=True,
            wait_for_rate_limit=wait_for_rate_limit) is not None

    def _rate_limit_delay(self) -> float:
        with self._lock:
            remaining = self._rate_limited_until - self._clock()
        return max(0.0, remaining)

    def _defer_for_rate_limit(self, seconds: float) -> None:
        until = self._clock() + seconds
        with self._lock:
            self._rate_limited_until = max(self._rate_limited_until, until)

    @staticmethod
    def _positive_seconds(value: object) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            seconds = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if not math.isfinite(seconds) or seconds <= 0.0:
            return None
        return seconds

    @classmethod
    def _retry_after_seconds(cls, error: HTTPError) -> float | None:
        """Read Telegram's retry delay; ``None`` for a non-429 HTTP error."""
        if error.code != 429:
            return None
        candidates: list[object] = []
        try:
            body = error.read(_MAX_RESPONSE_BYTES)
        except Exception:
            body = b""
        if body:
            try:
                parsed = json.loads(body.decode("utf-8", errors="replace"))
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                parameters = parsed.get("parameters")
                if isinstance(parameters, dict):
                    candidates.append(parameters.get("retry_after"))
        headers: Any = error.headers or {}
        candidates.append(headers.get("Retry-After"))
        for candidate in candidates:
            seconds = cls._positive_seconds(candidate)
            if seconds is not None:
                return min(seconds, _MAX_RETRY_AFTER_SECONDS)
        return _DEFAULT_RETRY_AFTER_SECONDS

    def _call_api(
        self,
        method: str,
        fields: dict[str, str],
        *,
        allow_not_modified: bool = False,
        wait_for_rate_limit: bool = True,
    ) -> dict[str, Any] | None:
        settings = self._settings
        if not settings.configured:
            logger.info("Telegram notification skipped: not configured")
            return None
        token = settings.bot_token
        endpoint = f"{TELEGRAM_API_BASE}/bot{quote(token, safe=':')}/{method}"
        body = urlencode(fields).encode("utf-8")
        delay = self._rate_limit_delay()
        if delay > 0.0:
            if not wait_for_rate_limit:
                return None
            self._sleep(delay)
        retried = False
        while True:
            request = Request(
                endpoint,
                data=body,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "User-Agent": _USER_AGENT,
                },
                method="POST",
            )
            try:
                with self._open(request, timeout=settings.timeout_seconds) as response:
                    payload = response.read(_MAX_RESPONSE_BYTES + 1)
            except HTTPError as error:
                retry_after = self._retry_after_seconds(error)
                if retry_after is None:
                    logger.warning(
                        "Telegram notification failed: %s",
                        _redact(str(error), token),
                    )
                    return None
                self._defer_for_rate_limit(retry_after)
                if not wait_for_rate_limit:
                    logger.info(
                        "Telegram stream edit deferred by rate limit: retry after %ss",
                        retry_after,
                    )
                    return None
                if retried:
                    logger.warning(
                        "Telegram notification failed: %s",
                        _redact(str(error), token),
                    )
                    return None
                logger.info(
                    "Telegram rate limited; retrying after %ss", retry_after,
                )
                self._sleep(retry_after)
                retried = True
                continue
            except Exception as error:
                logger.warning(
                    "Telegram notification failed: %s", _redact(str(error), token),
                )
                return None
            if len(payload) > _MAX_RESPONSE_BYTES:
                logger.warning(
                    "Telegram notification failed: response exceeded %d bytes",
                    _MAX_RESPONSE_BYTES,
                )
                return None
            return self._payload_accepted(payload, token, allow_not_modified)

    def _payload_accepted(
        self,
        payload: bytes,
        token: str,
        allow_not_modified: bool = False,
    ) -> dict[str, Any] | None:
        try:
            parsed = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError as error:
            logger.warning(
                "Telegram notification failed: invalid JSON response: %s",
                _redact(str(error), token),
            )
            return None
        if isinstance(parsed, dict) and parsed.get("ok") is True:
            return parsed
        if (
            allow_not_modified
            and isinstance(parsed, dict)
            and "message is not modified" in str(parsed.get("description", "")).lower()
        ):
            return parsed
        ok_value = parsed.get("ok") if isinstance(parsed, dict) else "non-object"
        logger.warning("Telegram notification rejected by API: ok=%s", ok_value)
        return None


class TelegramUpdatePoller:
    """Long-poll ``getUpdates`` and return only authorized text messages.

    The poller owns the update offset and advances it for every well-formed
    update — including ignored chats and non-text updates — so Telegram does
    not replay an unhandled update forever.
    """

    def __init__(
        self,
        settings: TelegramSettings,
        open_request: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings
        self._open = open_request or build_opener(_NoRedirect()).open
        self._offset: int | None = None

    def poll(self) -> list[TelegramMessage]:
        """Fetch one bounded batch of updates and return accepted messages."""
        if not self._settings.configured:
            logger.info("Telegram polling skipped: not configured")
            return []
        parsed = self._request("getUpdates", self._poll_fields())
        if parsed is None:
            return []
        updates = parsed.get("result")
        if not isinstance(updates, list):
            logger.warning("Telegram getUpdates returned a non-list result")
            return []
        messages: list[TelegramMessage] = []
        for update in updates:
            message = self._consume_update(update)
            if message is not None:
                messages.append(message)
        return messages

    def _poll_fields(self) -> dict[str, str]:
        fields = {
            "timeout": str(_GET_UPDATES_TIMEOUT_SECONDS),
            "allowed_updates": json.dumps(["message"]),
        }
        if self._offset is not None:
            fields["offset"] = str(self._offset)
        return fields

    def _consume_update(self, update: object) -> TelegramMessage | None:
        if not isinstance(update, dict):
            return None
        update_id = self._advance_offset(update.get("update_id"))
        if update_id is None:
            return None
        message = update.get("message")
        if not isinstance(message, dict):
            return None
        chat_id = self._authorized_chat_id(message)
        if chat_id is None:
            return None
        text = self._message_text(message)
        if text is None:
            return None
        return TelegramMessage(update_id=update_id, chat_id=chat_id, text=text)

    def _advance_offset(self, value: object) -> int | None:
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        next_offset = value + 1
        if self._offset is None or next_offset > self._offset:
            self._offset = next_offset
        return value

    def _authorized_chat_id(self, message: dict[str, Any]) -> str | None:
        chat = message.get("chat")
        if not isinstance(chat, dict):
            return None
        chat_id = chat.get("id")
        if not isinstance(chat_id, int) or isinstance(chat_id, bool):
            return None
        if str(chat_id) != self._settings.chat_id:
            return None
        return str(chat_id)

    @staticmethod
    def _message_text(message: dict[str, Any]) -> str | None:
        text = message.get("text")
        if not isinstance(text, str):
            return None
        text = text.strip()
        return text or None

    def _request(self, method: str, fields: dict[str, str]) -> dict[str, Any] | None:
        token = self._settings.bot_token
        endpoint = f"{TELEGRAM_API_BASE}/bot{quote(token, safe=':')}/{method}"
        body = urlencode(fields).encode("utf-8")
        request = Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": _USER_AGENT,
            },
            method="POST",
        )
        try:
            with self._open(
                request, timeout=_GET_UPDATES_REQUEST_TIMEOUT_SECONDS,
            ) as response:
                payload = response.read(_MAX_INBOUND_RESPONSE_BYTES + 1)
        except Exception as error:
            logger.warning(
                "Telegram polling failed: %s", _redact(str(error), token),
            )
            return None
        if len(payload) > _MAX_INBOUND_RESPONSE_BYTES:
            logger.warning(
                "Telegram polling failed: response exceeded %d bytes",
                _MAX_INBOUND_RESPONSE_BYTES,
            )
            return None
        return self._parse_response(payload, token)

    def _parse_response(
        self, payload: bytes, token: str,
    ) -> dict[str, Any] | None:
        try:
            parsed = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError as error:
            logger.warning(
                "Telegram polling failed: invalid JSON response: %s",
                _redact(str(error), token),
            )
            return None
        if isinstance(parsed, dict) and parsed.get("ok") is True:
            return parsed
        ok_value = parsed.get("ok") if isinstance(parsed, dict) else "non-object"
        logger.warning("Telegram getUpdates rejected by API: ok=%s", ok_value)
        return None


class TelegramPollingWorker:
    """Own the background long-poll thread and contain every per-update failure."""

    def __init__(
        self,
        poller: TelegramUpdatePoller,
        send: Callable[[str], bool],
        handler: TelegramMessageHandler,
        *,
        poll_interval: float = _POLL_INTERVAL_SECONDS,
    ) -> None:
        self._poller = poller
        self._send = send
        self._handler = handler
        self._poll_interval = max(0.0, poll_interval)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        """Start the polling thread once; return whether it was started."""
        with self._lock:
            if self._thread is not None or self._stop.is_set():
                return False
            thread = threading.Thread(
                target=self._run, name="telegram-inbound", daemon=True,
            )
            thread.start()
            self._thread = thread
        return True

    def close(self, timeout_seconds: float = 5.0) -> bool:
        """Signal stop and wait a bounded time for the worker thread."""
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(max(0.0, timeout_seconds))
        return not thread.is_alive()

    def _run(self) -> None:
        while not self._stop.is_set():
            messages = self._poll_safely()
            for message in messages:
                if self._stop.is_set():
                    return
                self._dispatch(message)
            if not messages:
                self._stop.wait(self._poll_interval)

    def _poll_safely(self) -> list[TelegramMessage]:
        try:
            return self._poller.poll()
        except Exception as error:
            logger.warning(
                "Telegram inbound polling failed: %s", type(error).__name__,
            )
            return []

    def _dispatch(self, message: TelegramMessage) -> None:
        try:
            reply = self._handler.handle(message.chat_id, message.text)
        except Exception as error:
            logger.warning(
                "Telegram inbound handler failed: %s", type(error).__name__,
            )
            reply = _HANDLER_ERROR_REPLY
        if not reply.strip():
            return
        try:
            self._send(reply)
        except Exception as error:
            logger.warning(
                "Telegram inbound reply failed: %s", type(error).__name__,
            )


__all__ = [
    "TELEGRAM_API_BASE",
    "TelegramClient",
    "TelegramMessage",
    "TelegramPollingWorker",
    "TelegramUpdatePoller",
]

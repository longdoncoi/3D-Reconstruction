"""Telegram notification and alert contracts (ADR 0065).

Covers the domain message formats, environment settings, Telegram Bot API
adapter boundaries, lifecycle construction/containment and the run hooks that
emit STARTED/RUNNING/WAITING/COMPLETED/CANCELLED notifications and alerts.
"""
from __future__ import annotations

import json
import threading
import time
import unittest
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs

from ai_assistant.adapters.telegram import (
    _MAX_RESPONSE_BYTES,
    TELEGRAM_API_BASE,
    TelegramClient,
    _NoRedirect,
    _redact,
)
from ai_assistant.agents.approval_service import ApprovalService
from ai_assistant.agents.context import AgentRunContext
from ai_assistant.agents.deps import RunDeps
from ai_assistant.agents.models import (
    AgentApproveRequest,
    AgentCancelRequest,
    AgentExecuteRequest,
    AgentUiActionResultRequest,
)
from ai_assistant.agents.notifications import (
    DEFAULT_AGENT_NAME,
    LifecycleNotifier,
    classify_error,
    model_description,
    new_alert_id,
)
from ai_assistant.agents.pending_store import MemoryPendingStore
from ai_assistant.agents.runner import run_langgraph_agent
from ai_assistant.agents.service import AgentService
from ai_assistant.agents.ui_action_service import UIActionService
from ai_assistant.application.coordination import TaskCoordinator
from ai_assistant.bootstrap.server import _create_telegram_notifier
from ai_assistant.domain.memory import DEFAULT_MEMORY_OWNER
from ai_assistant.domain.notifications import (
    SEPARATOR,
    STREAM_TEXT_LIMIT,
    TIMESTAMP_FORMAT,
    AgentAlert,
    AgentNotification,
    AlertSeverity,
    NotificationStatus,
    format_alert,
    format_notification,
    format_stream_text,
    format_timestamp,
)
from ai_assistant.settings import TelegramSettings, telegram_settings

SAMPLE_TIME = datetime(2026, 12, 25, 17, 30)
TOKEN = "123456789:TEST-TOKEN"


def _notification(**overrides) -> AgentNotification:
    values = {
        "task_id": "TASK-0025",
        "agent_name": "ResearchAgent",
        "task_name": "Phân tích dữ liệu bán hàng",
        "status": NotificationStatus.COMPLETED,
        "duration": 42.5,
        "timestamp": SAMPLE_TIME,
        "model": "Qwen3-8B-Q4_K_M",
        "progress": 100,
        "output": "reports/sales_analysis.xlsx",
        "summary": "Đã phân tích dữ liệu và tạo báo cáo.",
    }
    values.update(overrides)
    return AgentNotification(**values)


def _alert(**overrides) -> AgentAlert:
    values = {
        "alert_id": "ALT-0012",
        "agent_name": "CodingAgent",
        "task_id": "TASK-0025",
        "severity": AlertSeverity.ERROR,
        "error_type": "MODEL_TIMEOUT",
        "error_message": "LLM response timeout after 120s.",
        "component": "Qwen3 Local LLM",
        "retry_count": 3,
        "timestamp": datetime(2026, 12, 25, 17, 35),
        "suggested_action": [
            "Kiểm tra llama-server.",
            "Kiểm tra CPU/RAM.",
            "Khởi động lại nhiệm vụ.",
        ],
        "action_required": True,
    }
    values.update(overrides)
    return AgentAlert(**values)


class _RecordingPort:
    def __init__(self, *, fail: bool = False) -> None:
        self.notifications: list[AgentNotification] = []
        self.alerts: list[AgentAlert] = []
        self.streams: list[tuple[str, str]] = []
        self.fail = fail

    def notify(self, notification: AgentNotification) -> bool:
        if self.fail:
            reason = "port down"
            raise RuntimeError(reason)
        self.notifications.append(notification)
        return True

    def alert(self, alert: AgentAlert) -> bool:
        if self.fail:
            reason = "port down"
            raise RuntimeError(reason)
        self.alerts.append(alert)
        return True

    def stream(self, task_id: str, delta: str) -> bool:
        if self.fail:
            reason = "port down"
            raise RuntimeError(reason)
        self.streams.append((task_id, delta))
        return True


class DomainFormatTests(unittest.TestCase):
    def test_completed_notification_matches_the_exact_sample(self) -> None:
        expected = "\n".join([
            "✅ AI AGENT NOTIFICATION",
            SEPARATOR,
            "",
            "🆔 Task ID: TASK-0025",
            "🤖 Agent: ResearchAgent",
            "📋 Task: Phân tích dữ liệu bán hàng",
            "",
            "📊 Status: COMPLETED",
            "📈 Progress: 100%",
            "",
            "🧠 Model: Qwen3-8B-Q4_K_M",
            "⏱ Duration: 42.5s",
            "🕒 Completed: 25/12/2026 17:30",
            "",
            "📁 Output:",
            "reports/sales_analysis.xlsx",
            "",
            "📝 Summary:",
            "Đã phân tích dữ liệu và tạo báo cáo.",
            "",
            SEPARATOR,
            "✅ No action required",
        ])
        self.assertEqual(format_notification(_notification()), expected)
        self.assertEqual(format_timestamp(SAMPLE_TIME), "25/12/2026 17:30")
        self.assertEqual(TIMESTAMP_FORMAT, "%d/%m/%Y %H:%M")
        self.assertEqual(len(SEPARATOR), 20)

    def test_every_notification_status_and_progress_clamp(self) -> None:
        cases = [
            (NotificationStatus.STARTED, "Started"),
            (NotificationStatus.RUNNING, "Running"),
            (NotificationStatus.WAITING, "Waiting"),
            (NotificationStatus.COMPLETED, "Completed"),
            (NotificationStatus.PAUSED, "Paused"),
            (NotificationStatus.CANCELLED, "Cancelled"),
        ]
        for status, label in cases:
            rendered = format_notification(_notification(status=status, progress=-5))
            self.assertIn(f"📊 Status: {status.value}", rendered)
            self.assertIn(f"🕒 {label}: 25/12/2026 17:30", rendered)
            self.assertIn("📈 Progress: 0%", rendered)
            self.assertIn("✅ No action required", rendered)
        high = format_notification(_notification(progress=150))
        self.assertIn("📈 Progress: 100%", high)

    def test_error_alert_matches_the_exact_sample(self) -> None:
        expected = "\n".join([
            "🚨 AGENT ALERT",
            SEPARATOR,
            "",
            "🆔 Alert ID: ALT-0012",
            "🤖 Agent: CodingAgent",
            "🆔 Task ID: TASK-0025",
            "",
            "🔥 Severity: ERROR",
            "",
            "❌ Error Type: MODEL_TIMEOUT",
            "📍 Component: Qwen3 Local LLM",
            "",
            "📝 Error Message:",
            "LLM response timeout after 120s.",
            "",
            "🔁 Retry Count: 3/3",
            "🕒 Timestamp: 25/12/2026 17:35",
            "",
            "🔧 Suggested Action:",
            "1. Kiểm tra llama-server.",
            "2. Kiểm tra CPU/RAM.",
            "3. Khởi động lại nhiệm vụ.",
            "",
            "👤 Action Required: YES",
            "",
            SEPARATOR,
            "⚠️ Manual intervention required",
        ])
        self.assertEqual(format_alert(_alert()), expected)
        custom_limit = format_alert(_alert(retry_count=2, retry_limit=5))
        self.assertIn("🔁 Retry Count: 2/5", custom_limit)

    def test_every_alert_severity_and_action_required_fork(self) -> None:
        for severity in AlertSeverity:
            rendered = format_alert(_alert(severity=severity, action_required=True))
            self.assertIn(f"🔥 Severity: {severity.value}", rendered)
            self.assertIn("👤 Action Required: YES", rendered)
            self.assertIn("⚠️ Manual intervention required", rendered)
        ok = format_alert(_alert(
            severity=AlertSeverity.INFO,
            suggested_action=["Theo dõi."],
            action_required=False,
        ))
        self.assertIn("1. Theo dõi.", ok)
        self.assertIn("👤 Action Required: NO", ok)
        self.assertIn("✅ No action required", ok)
        self.assertNotIn("⚠️", ok)

    def test_streamed_text_is_bounded_and_rendered_in_both_messages(self) -> None:
        exact = "a" * STREAM_TEXT_LIMIT
        self.assertEqual(format_stream_text(exact), exact)
        overflow = "x" + "y" * STREAM_TEXT_LIMIT
        truncated = format_stream_text(overflow)
        self.assertEqual(truncated, "…" + "y" * STREAM_TEXT_LIMIT)
        self.assertEqual(len(truncated), STREAM_TEXT_LIMIT + 1)

        notification = format_notification(_notification(
            status=NotificationStatus.RUNNING, stream_text=overflow,
        ))
        self.assertIn("📝 Summary:\n" + truncated, notification)
        self.assertNotIn("Streaming:", notification)
        self.assertNotIn("Streaming:", format_notification(_notification()))
        alert = format_alert(_alert(stream_text="partial"))
        self.assertIn("📡 Streaming:\npartial", alert)
        self.assertNotIn("Streaming:", format_alert(_alert()))

    def test_na_or_empty_output_section_is_omitted(self) -> None:
        for output in ("", "   ", "N/A", "n/a"):
            with self.subTest(output=output):
                rendered = format_notification(_notification(output=output))
                self.assertNotIn("📁 Output:", rendered)
        with_file = format_notification(_notification(output="out/report.csv"))
        self.assertIn("📁 Output:\nout/report.csv", with_file)

    def test_summary_merges_streaming_during_run_and_keeps_final_on_completion(self) -> None:
        completed = format_notification(_notification(
            status=NotificationStatus.COMPLETED,
            summary="Giá vàng hôm nay là 85 triệu.",
            stream_text="Giá vàng hôm nay là 85 triệu.",
        ))
        self.assertIn("📝 Summary:\nGiá vàng hôm nay là 85 triệu.", completed)
        self.assertNotIn("📡 Streaming:", completed)

        completed_empty_summary = format_notification(_notification(
            status=NotificationStatus.COMPLETED,
            summary="   ",
            stream_text="Nội dung stream cuối",
        ))
        self.assertIn("📝 Summary:\nNội dung stream cuối", completed_empty_summary)
        self.assertNotIn("📡 Streaming:", completed_empty_summary)

        running = format_notification(_notification(
            status=NotificationStatus.RUNNING,
            summary="Agent đang xử lý nhiệm vụ.",
            stream_text="Giá vàng hôm nay",
        ))
        self.assertIn("📝 Summary:\nGiá vàng hôm nay", running)
        self.assertNotIn("Agent đang xử lý nhiệm vụ.", running)
        self.assertNotIn("📡 Streaming:", running)


class TelegramSettingsTests(unittest.TestCase):
    def test_defaults_and_configured_gate(self) -> None:
        default = TelegramSettings.from_env({})
        self.assertTrue(default.enabled)
        self.assertEqual((default.bot_token, default.chat_id), ("", ""))
        self.assertEqual(default.timeout_seconds, 10)
        self.assertFalse(default.configured)
        self.assertFalse(TelegramSettings(True, "", "chat", 5).configured)
        self.assertFalse(TelegramSettings(True, "token", "", 5).configured)
        self.assertFalse(TelegramSettings(False, "token", "chat", 5).configured)
        self.assertTrue(TelegramSettings(True, "token", "chat", 5).configured)

    def test_bounds_stripping_switch_and_accessor(self) -> None:
        env = {
            "AI_TELEGRAM_ENABLED": "0",
            "TELEGRAM_BOT_TOKEN": "  token  ",
            "TELEGRAM_CHAT_ID": "  42  ",
            "AI_TELEGRAM_TIMEOUT": "99",
        }
        settings = TelegramSettings.from_env(env)
        self.assertFalse(settings.enabled)
        self.assertEqual((settings.bot_token, settings.chat_id), ("token", "42"))
        self.assertEqual(settings.timeout_seconds, 30)
        self.assertEqual(TelegramSettings.from_env({"AI_TELEGRAM_TIMEOUT": "0"}).timeout_seconds, 1)
        self.assertEqual(TelegramSettings.from_env({"AI_TELEGRAM_TIMEOUT": "4"}).timeout_seconds, 4)
        self.assertEqual(telegram_settings(env), settings)


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.read_limits: list[int] = []

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, limit: int) -> bytes:
        self.read_limits.append(limit)
        return self.payload[:limit]


def _http_error(
    code: int,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    *,
    fail_read: bool = False,
) -> HTTPError:
    class _Body(BytesIO):
        def read(self, size: int = -1) -> bytes:
            if fail_read:
                reason = "body unavailable"
                raise OSError(reason)
            return super().read(size)

    return HTTPError(
        f"{TELEGRAM_API_BASE}/bot{TOKEN}/sendMessage",
        code,
        "Too Many Requests" if code == 429 else "Error",
        headers or {},
        _Body(body),
    )


class TelegramClientTests(unittest.TestCase):
    def _settings(self, **overrides) -> TelegramSettings:
        values = {"enabled": True, "bot_token": TOKEN, "chat_id": "424242",
                  "timeout_seconds": 7}
        values.update(overrides)
        return TelegramSettings(**values)

    def test_notify_and_alert_post_exact_text_to_bot_endpoint(self) -> None:
        calls: list[tuple[object, int]] = []

        def opener(request, *, timeout):
            calls.append((request, timeout))
            return _Response(b'{"ok": true}')

        client = TelegramClient(self._settings(), opener)
        notification = _notification()
        alert = _alert()
        self.assertTrue(client.notify(notification))
        self.assertTrue(client.alert(alert))
        self.assertEqual(len(calls), 2)
        first_request, first_timeout = calls[0]
        second_request, _ = calls[1]
        self.assertEqual(first_timeout, 7)
        self.assertEqual(first_request.get_method(), "POST")
        self.assertEqual(
            first_request.full_url,
            f"{TELEGRAM_API_BASE}/bot{TOKEN}/sendMessage",
        )
        self.assertEqual(first_request.get_header("Content-type"),
                         "application/x-www-form-urlencoded")
        self.assertEqual(first_request.get_header("User-agent"),
                         "3D-Reconstruction-AIAssistant/3.0")
        first_body = parse_qs(first_request.data.decode("utf-8"))
        self.assertEqual(first_body, {
            "chat_id": ["424242"],
            "text": [format_notification(notification)],
        })
        second_body = parse_qs(second_request.data.decode("utf-8"))
        self.assertEqual(second_body["text"], [format_alert(alert)])

    def test_unconfigured_client_skips_delivery(self) -> None:
        called = False

        def opener(*_args, **_kwargs):
            nonlocal called
            called = True
            return _Response(b'{"ok": true}')

        with self.assertLogs("ai_assistant.adapters.telegram", level="INFO") as logs:
            client = TelegramClient(self._settings(enabled=False), opener)
            self.assertFalse(client.notify(_notification()))
        self.assertFalse(called)
        self.assertIn("not configured", "\n".join(logs.output))

    def test_default_opener_redirect_handler_and_redact_helper(self) -> None:
        client = TelegramClient(self._settings())
        self.assertTrue(callable(client._open))
        request = object()
        self.assertIsNone(_NoRedirect().redirect_request(
            request, None, 302, "", None, "https://other.example",
        ))
        self.assertEqual(_redact("prefix SECRET suffix", "SECRET"), "prefix *** suffix")

    def test_delivery_exception_is_contained_and_token_redacted(self) -> None:
        def opener(*_args, **_kwargs):
            reason = f"request to {TOKEN} failed"
            raise RuntimeError(reason)

        client = TelegramClient(self._settings(), opener)
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(client.notify(_notification()))
        output = "\n".join(logs.output)
        self.assertIn("***", output)
        self.assertNotIn(TOKEN, output)
        self.assertIn("Telegram notification failed", output)

    def test_oversized_and_invalid_payloads_are_rejected(self) -> None:
        oversized = TelegramClient(
            self._settings(),
            lambda *_args, **_kwargs: _Response(b"x" * (_MAX_RESPONSE_BYTES + 1)),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(oversized.notify(_notification()))
        self.assertIn(f"exceeded {_MAX_RESPONSE_BYTES} bytes", "\n".join(logs.output))

        invalid = TelegramClient(
            self._settings(),
            lambda *_args, **_kwargs: _Response(b"not-json"),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(invalid.alert(_alert()))
        self.assertIn("invalid JSON", "\n".join(logs.output))

    def test_api_rejection_and_non_object_payloads_return_false(self) -> None:
        cases = [
            (b'{"ok": false}', "ok=False"),
            (b"{}", "ok=None"),
            (b"[]", "ok=non-object"),
            (b'{"ok": 1}', "ok=1"),
        ]
        for payload, expected in cases:
            client = TelegramClient(
                self._settings(),
                lambda *_args, _payload=payload, **_kwargs: _Response(_payload),
            )
            with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
                self.assertFalse(client.notify(_notification()))
            self.assertIn(expected, "\n".join(logs.output))

    def test_one_message_is_edited_in_place_across_five_progress_milestones(self) -> None:
        calls: list[tuple[str, dict]] = []
        message_ids = iter([101, 202])

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            body = parse_qs(request.data.decode("utf-8"))
            calls.append((method, body))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": next(message_ids)}}
                return _Response(json.dumps(payload).encode("utf-8"))
            return _Response(b'{"ok": true, "result": true}')

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        milestones = [
            (NotificationStatus.STARTED, 0),
            (NotificationStatus.RUNNING, 25),
            (NotificationStatus.RUNNING, 50),
            (NotificationStatus.RUNNING, 75),
            (NotificationStatus.COMPLETED, 100),
        ]
        for status, progress in milestones:
            notification = _notification(
                task_id="TASK-1", status=status, progress=progress,
            )
            self.assertTrue(client.notify(notification))
        self.assertEqual([method for method, _ in calls], [
            "sendMessage",
            "editMessageText",
            "editMessageText",
            "editMessageText",
            "editMessageText",
        ])
        self.assertEqual(calls[0][1], {
            "chat_id": ["424242"],
            "text": [format_notification(_notification(
                task_id="TASK-1", status=NotificationStatus.STARTED, progress=0,
            ))],
        })
        for index, ((status, progress), (_, body)) in enumerate(
            zip(milestones[1:], calls[1:], strict=True), start=1,
        ):
            self.assertEqual(
                calls[index][0], "editMessageText",
            )
            self.assertEqual(body["chat_id"], ["424242"])
            self.assertEqual(body["message_id"], ["101"])
            self.assertEqual(body["text"], [format_notification(_notification(
                task_id="TASK-1", status=status, progress=progress,
            ))])
        self.assertEqual(calls[-1][1]["text"], [format_notification(_notification(
            task_id="TASK-1", status=NotificationStatus.COMPLETED, progress=100,
        ))])

        # A terminal notification releases the tracked message; the next run
        # sends a fresh message and edits that one instead.
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED, progress=0,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        self.assertEqual(calls[-2][0], "sendMessage")
        self.assertEqual(calls[-1][0], "editMessageText")
        self.assertEqual(calls[-1][1]["message_id"], ["202"])

    def test_started_while_tracked_opens_a_fresh_message(self) -> None:
        calls: list[tuple[str, dict]] = []
        message_ids = iter([11, 12])

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            calls.append((method, parse_qs(request.data.decode("utf-8"))))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": next(message_ids)}}
                return _Response(json.dumps(payload).encode("utf-8"))
            return _Response(b'{"ok": true, "result": true}')

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        self.assertEqual([method for method, _ in calls], [
            "sendMessage", "sendMessage", "editMessageText",
        ])
        self.assertEqual(calls[-1][1]["message_id"], ["12"])

    def test_non_terminal_and_terminal_edit_failures(self) -> None:
        calls: list[tuple[str, dict]] = []
        edit_ok = [True]
        next_id = iter([31, 32])

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            calls.append((method, parse_qs(request.data.decode("utf-8"))))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": next(next_id)}}
                return _Response(json.dumps(payload).encode("utf-8"))
            if edit_ok[0]:
                return _Response(b'{"ok": true, "result": true}')
            return _Response(b'{"ok": false, "description": "Bad Request"}')

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        edit_ok[0] = False
        self.assertFalse(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        edit_ok[0] = True
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=50,
        )))
        edit_ok[0] = False
        self.assertFalse(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.COMPLETED, progress=100,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        self.assertEqual([method for method, _ in calls], [
            "sendMessage", "editMessageText", "editMessageText",
            "editMessageText", "sendMessage",
        ])
        self.assertEqual(calls[1][1]["message_id"], ["31"])
        self.assertEqual(calls[2][1]["message_id"], ["31"])
        self.assertEqual(calls[3][1]["message_id"], ["31"])
        self.assertEqual(calls[4][1]["text"], [format_notification(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        ))])

    def test_edit_accepts_benign_not_modified_and_rejects_real_errors(self) -> None:
        responses = iter([
            b'{"ok": true, "result": {"message_id": 7}}',
            b'{"ok": false, "description": "Bad Request: message is not modified"}',
            b'{"ok": false, "description": "Bad Request: chat not found"}',
        ])

        def opener(request, *, timeout):
            return _Response(next(responses))

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(client.notify(_notification(
                task_id="TASK-1", status=NotificationStatus.RUNNING, progress=50,
            )))
        self.assertIn("ok=False", "\n".join(logs.output))

        # sendMessage must not treat the edit-only benign answer as accepted.
        benign_send = TelegramClient(
            self._settings(),
            lambda *_args, **_kwargs: _Response(
                b'{"ok": false, "description": "message is not modified"}',
            ),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING"):
            self.assertFalse(benign_send.notify(_notification(
                task_id="TASK-2", status=NotificationStatus.STARTED,
            )))
        non_object_edit = TelegramClient(
            self._settings(),
            lambda *_args, **_kwargs: _Response(b"[]"),
        )
        self.assertTrue(non_object_edit.notify(_notification(
            task_id="TASK-3", status=NotificationStatus.STARTED,
        )) is False)

    def test_notification_without_a_valid_message_id_is_not_tracked(self) -> None:
        self.assertIsNone(TelegramClient._message_id({"result": {"message_id": True}}))
        self.assertIsNone(TelegramClient._message_id({"result": {"message_id": "5"}}))
        self.assertIsNone(TelegramClient._message_id({"result": []}))
        self.assertEqual(TelegramClient._message_id({"result": {"message_id": 9}}), 9)

        calls: list[str] = []

        def opener(request, *, timeout):
            calls.append(str(request.full_url).rsplit("/", 1)[-1])
            if len(calls) == 1:
                return _Response(b'{"ok": true, "result": true}')
            payload = {"ok": True, "result": {"message_id": True}}
            return _Response(json.dumps(payload).encode("utf-8"))

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        self.assertEqual(calls, ["sendMessage", "sendMessage"])

        terminal_send = TelegramClient(
            self._settings(),
            lambda *_args, **_kwargs: _Response(
                b'{"ok": true, "result": {"message_id": 5}}',
            ),
            clock=lambda: 0.0,
        )
        self.assertTrue(terminal_send.notify(_notification(
            task_id="TASK-9", status=NotificationStatus.COMPLETED,
        )))
        self.assertNotIn("TASK-9", terminal_send._tracked)

    def test_rate_limited_notification_retries_after_retry_after(self) -> None:
        calls: list[str] = []
        sleeps: list[float] = []
        now = [100.0]

        def sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        responses: list[object] = [
            _http_error(
                429,
                b'{"ok": false, "error_code": 429, "parameters": {"retry_after": 4}}',
            ),
            _Response(b'{"ok": true, "result": {"message_id": 41}}'),
        ]

        def opener(request, *, timeout):
            calls.append(str(request.full_url).rsplit("/", 1)[-1])
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        client = TelegramClient(
            self._settings(), opener, clock=lambda: now[0], sleep=sleeper,
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="INFO") as logs:
            self.assertTrue(client.notify(_notification(
                task_id="TASK-RL", status=NotificationStatus.STARTED,
            )))
        output = "\n".join(logs.output)
        self.assertEqual(calls, ["sendMessage", "sendMessage"])
        self.assertEqual(sleeps, [4.0])
        self.assertIn("Telegram rate limited; retrying after 4.0s", output)
        self.assertNotIn("Telegram notification failed", output)
        self.assertEqual(client._tracked["TASK-RL"].message_id, 41)

    def test_retry_after_parsing_variants(self) -> None:
        parse = TelegramClient._retry_after_seconds
        self.assertIsNone(parse(_http_error(500, b"{}")))
        self.assertEqual(parse(_http_error(
            429,
            b'{"parameters": {"retry_after": "2.5"}}',
            {"Retry-After": "9"},
        )), 2.5)
        self.assertEqual(parse(_http_error(
            429,
            b'{"parameters": {"retry_after": "invalid"}}',
            {"Retry-After": "7"},
        )), 7.0)
        self.assertEqual(parse(_http_error(
            429,
            b"not-json",
            {"Retry-After": "6"},
        )), 6.0)
        self.assertEqual(parse(_http_error(
            429,
            b'{"parameters": "not-a-dict"}',
            {"Retry-After": "5"},
        )), 5.0)
        self.assertEqual(parse(_http_error(429, b"", {})), 1.0)
        self.assertEqual(parse(_http_error(429, b"", {}, fail_read=True)), 1.0)
        self.assertEqual(parse(HTTPError(
            "https://api.telegram.org", 429, "Too Many Requests", None,
            BytesIO(b""),
        )), 1.0)
        self.assertEqual(parse(_http_error(
            429,
            b'{"parameters": {"retry_after": 999}}',
        )), 30.0)
        self.assertEqual(parse(_http_error(
            429,
            b'{"parameters": {"retry_after": true}}',
            {"Retry-After": "7"},
        )), 7.0)
        for invalid in ("abc", 0, -2, "nan", "inf", None):
            with self.subTest(invalid=invalid):
                body = json.dumps({"parameters": {"retry_after": invalid}}).encode()
                self.assertEqual(parse(_http_error(429, body)), 1.0)

    def test_rate_limit_exhausted_retry_logs_failure_and_honours_cooldown(
        self,
    ) -> None:
        calls = 0
        sleeps: list[float] = []
        now = [0.0]
        failing = [True]

        def sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            if failing[0]:
                raise _http_error(
                    429, b'{"parameters": {"retry_after": 2}}',
                )
            return _Response(b'{"ok": true, "result": {"message_id": 88}}')

        client = TelegramClient(
            self._settings(), opener, clock=lambda: now[0], sleep=sleeper,
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(client.notify(_notification(
                task_id="TASK-429", status=NotificationStatus.STARTED,
            )))
        output = "\n".join(logs.output)
        self.assertIn(
            "Telegram notification failed: HTTP Error 429: Too Many Requests",
            output,
        )
        self.assertNotIn(TOKEN, output)
        self.assertEqual(calls, 2)
        self.assertEqual(sleeps, [2.0])
        self.assertNotIn("TASK-429", client._tracked)

        failing[0] = False
        self.assertTrue(client.notify(_notification(
            task_id="TASK-429", status=NotificationStatus.STARTED,
        )))
        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [2.0, 2.0])
        self.assertEqual(client._tracked["TASK-429"].message_id, 88)

    def test_rate_limit_cooldown_never_shrinks_and_expires_to_zero(self) -> None:
        now = [0.0]
        client = TelegramClient(
            self._settings(),
            lambda *_args, **_kwargs: self.fail("cooldown arithmetic must not call"),
            clock=lambda: now[0],
        )
        client._defer_for_rate_limit(10.0)
        now[0] = 2.0
        client._defer_for_rate_limit(1.0)
        self.assertEqual(client._rate_limit_delay(), 8.0)
        now[0] = 20.0
        self.assertEqual(client._rate_limit_delay(), 0.0)

    def test_non_429_http_error_is_not_retried(self) -> None:
        calls = 0

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            raise _http_error(500, b"boom")

        client = TelegramClient(
            self._settings(), opener, clock=lambda: 0.0,
            sleep=lambda _seconds: self.fail("non-429 must not sleep"),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(client.notify(_notification(
                task_id="TASK-500", status=NotificationStatus.STARTED,
            )))
        self.assertEqual(calls, 1)
        self.assertIn("Telegram notification failed: HTTP Error 500", "\n".join(logs.output))

    def test_stream_defers_during_rate_limit_cooldown_then_flushes_live_text(
        self,
    ) -> None:
        bodies: list[dict] = []
        calls = 0
        sleeps: list[float] = []
        now = [0.0]
        limited = [False]

        def sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            body = parse_qs(request.data.decode("utf-8"))
            bodies.append(body)
            if limited[0]:
                raise _http_error(
                    429, b'{"parameters": {"retry_after": 4}}',
                )
            method = str(request.full_url).rsplit("/", 1)[-1]
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": 66}}
                return _Response(json.dumps(payload).encode("utf-8"))
            return _Response(b'{"ok": true, "result": true}')

        client = TelegramClient(
            self._settings(), opener, clock=lambda: now[0], sleep=sleeper,
        )
        self.assertTrue(client.notify(_notification(
            task_id="TASK-RL", status=NotificationStatus.STARTED, progress=0,
        )))

        now[0] = 2.0
        self.assertTrue(client.stream("TASK-RL", "pre"))
        self.assertEqual(calls, 1)

        now[0] = 3.0
        limited[0] = True
        with self.assertLogs("ai_assistant.adapters.telegram", level="INFO") as logs:
            self.assertFalse(client.stream("TASK-RL", "A"))
        self.assertIn(
            "Telegram stream edit deferred by rate limit: retry after 4.0s",
            "\n".join(logs.output),
        )
        self.assertEqual(sleeps, [])
        self.assertEqual(calls, 2)
        self.assertEqual(client._tracked["TASK-RL"].stream_text, "preA")
        limited[0] = False

        now[0] = 4.0
        self.assertTrue(client.stream("TASK-RL", "B"))
        self.assertIsNone(client._call_api(
            "editMessageText", {}, wait_for_rate_limit=False,
        ))
        self.assertEqual(calls, 2)

        self.assertTrue(client.notify(_notification(
            task_id="TASK-RL", status=NotificationStatus.RUNNING, progress=25,
            stream_text="",
        )))
        self.assertEqual(sleeps, [3.0])
        self.assertEqual(calls, 3)
        self.assertIn("📊 Status: RUNNING", bodies[-1]["text"][0])
        self.assertIn("📈 Progress: 25%", bodies[-1]["text"][0])
        self.assertIn("📝 Summary:\npreAB", bodies[-1]["text"][0])
        self.assertNotIn("📡 Streaming:", bodies[-1]["text"][0])

        now[0] = 9.5
        self.assertTrue(client.stream("TASK-RL", "C"))
        self.assertEqual(calls, 3)
        now[0] = 10.0
        self.assertTrue(client.stream("TASK-RL", "D"))
        self.assertEqual(calls, 4)
        self.assertIn("📝 Summary:\npreABCD", bodies[-1]["text"][0])
        self.assertNotIn("📡 Streaming:", bodies[-1]["text"][0])

    def test_stream_updates_are_throttled_and_edit_the_notification(self) -> None:
        calls: list[tuple[str, dict]] = []
        now = [0.0]

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            body = parse_qs(request.data.decode("utf-8"))
            calls.append((method, body))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": 55}}
                return _Response(json.dumps(payload).encode("utf-8"))
            return _Response(b'{"ok": true, "result": true}')

        client = TelegramClient(self._settings(), opener, clock=lambda: now[0])
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED, progress=0,
        )))
        now[0] = 0.2
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.RUNNING, progress=25,
        )))
        now[0] = 1.2
        self.assertTrue(client.stream("TASK-1", "Hel"))
        now[0] = 2.5
        self.assertTrue(client.stream("TASK-1", "lo"))
        self.assertEqual([method for method, _ in calls], [
            "sendMessage", "editMessageText",
        ])
        now[0] = 3.3
        self.assertTrue(client.stream("TASK-1", "!"))
        self.assertEqual(calls[-1][0], "editMessageText")
        self.assertEqual(calls[-1][1]["message_id"], ["55"])
        self.assertIn("📝 Summary:\nHello!", calls[-1][1]["text"][0])
        self.assertNotIn("📡 Streaming:", calls[-1][1]["text"][0])
        self.assertEqual(len(calls), 3)

        now[0] = 9.0
        self.assertTrue(client.stream("TASK-1", ""))
        self.assertFalse(client.stream("other", "x"))
        self.assertEqual(len(calls), 3)

        now[0] = 2.5
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.COMPLETED, progress=100,
        )))
        self.assertFalse(client.stream("TASK-1", "late"))

    def test_stream_failure_keeps_text_and_stale_edit_cannot_overwrite_new_tracker(
        self,
    ) -> None:
        calls: list[dict] = []
        now = [0.0]
        edit_ok = [False]

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            calls.append(parse_qs(request.data.decode("utf-8")))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": 9}}
                return _Response(json.dumps(payload).encode("utf-8"))
            if edit_ok[0]:
                return _Response(b'{"ok": true, "result": true}')
            return _Response(b'{"ok": false}')

        client = TelegramClient(self._settings(), opener, clock=lambda: now[0])
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        now[0] = 3.0
        self.assertFalse(client.stream("TASK-1", "A"))
        edit_ok[0] = True
        self.assertTrue(client.stream("TASK-1", "B"))
        self.assertIn("📝 Summary:\nAB", calls[-1]["text"][0])
        self.assertNotIn("📡 Streaming:", calls[-1]["text"][0])
        self.assertEqual(self._tracked_state(client, "TASK-1").stream_text, "AB")

        # A throttled delta whose tracked entry vanished is a harmless no-op.
        client2 = TelegramClient(self._settings(), opener, clock=lambda: now[0])
        self.assertTrue(client2.notify(_notification(
            task_id="TASK-2", status=NotificationStatus.STARTED,
        )))
        client2._clock = lambda: (client2._tracked.clear(), 0.0)[1]
        self.assertTrue(client2.stream("TASK-2", "drop"))

        # A completed edit for an older tracker must not clobber the new one.
        client3 = TelegramClient(self._settings(), opener, clock=lambda: now[0])
        self.assertTrue(client3.notify(_notification(
            task_id="TASK-3", status=NotificationStatus.STARTED,
        )))
        replacement = self._tracked_state(client3, "TASK-3")
        self.assertEqual(replacement.message_id, 9)

        def stale_opener(request, *, timeout):
            if str(request.full_url).endswith("/editMessageText"):
                client3._tracked["TASK-3"] = type(replacement)(
                    message_id=999,
                    notification=replacement.notification,
                    stream_text="fresh",
                    last_edit_at=0.0,
                    recorded_at=0.0,
                )
                return _Response(b'{"ok": true, "result": true}')
            return _Response(b'{"ok": true, "result": true}')

        client3._open = stale_opener
        client3._clock = lambda: 6.0
        self.assertTrue(client3.stream("TASK-3", "stale"))
        self.assertEqual(client3._tracked["TASK-3"].message_id, 999)
        self.assertEqual(client3._tracked["TASK-3"].stream_text, "fresh")

    @staticmethod
    def _tracked_state(client: TelegramClient, task_id: str):
        return client._tracked[task_id]

    def test_alert_carries_tracked_stream_text_only_when_missing(self) -> None:
        bodies: list[dict] = []

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            bodies.append(parse_qs(request.data.decode("utf-8")))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": 12}}
                return _Response(json.dumps(payload).encode("utf-8"))
            return _Response(b'{"ok": true, "result": true}')

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        self.assertTrue(client.notify(_notification(
            task_id="TASK-1", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.stream("TASK-1", "partial"))
        self.assertTrue(client.alert(_alert(task_id="TASK-1", stream_text="")))
        self.assertIn("📡 Streaming:\npartial", bodies[-1]["text"][0])
        self.assertFalse(client.stream("TASK-1", "late"))

        self.assertTrue(client.notify(_notification(
            task_id="TASK-2", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.stream("TASK-2", "live"))
        self.assertTrue(client.alert(_alert(task_id="TASK-2", stream_text="explicit")))
        self.assertIn("📡 Streaming:\nexplicit", bodies[-1]["text"][0])
        self.assertNotIn("live", bodies[-1]["text"][0])

        self.assertTrue(client.notify(_notification(
            task_id="TASK-3", status=NotificationStatus.STARTED,
        )))
        self.assertTrue(client.alert(_alert(task_id="TASK-3", stream_text="")))
        self.assertNotIn("Streaming:", bodies[-1]["text"][0])

    def test_edits_refresh_status_duration_output_summary_and_timestamp(self) -> None:
        calls: list[tuple[str, dict]] = []
        now = [1.0]

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            body = parse_qs(request.data.decode("utf-8"))
            calls.append((method, body))
            if method == "sendMessage":
                payload = {"ok": True, "result": {"message_id": 70}}
                return _Response(json.dumps(payload).encode("utf-8"))
            return _Response(b'{"ok": true, "result": true}')

        client = TelegramClient(
            self._settings(),
            opener,
            clock=lambda: now[0],
            wall_clock=lambda: datetime(2026, 12, 25, 17, 32),
        )
        self.assertTrue(client.notify(_notification(
            task_id="TASK-R", status=NotificationStatus.STARTED, progress=0,
            duration=0.0, timestamp=datetime(2026, 12, 25, 17, 30),
            output="N/A", summary="Bắt đầu",
        )))
        now[0] = 2.0
        self.assertTrue(client.notify(_notification(
            task_id="TASK-R", status=NotificationStatus.RUNNING, progress=50,
            duration=2.0, timestamp=datetime(2026, 12, 25, 17, 31),
            output="draft.xlsx", summary="Đang phân tích", stream_text="abc",
        )))
        body = calls[-1][1]["text"][0]
        for expected in (
            "📊 Status: RUNNING", "📈 Progress: 50%", "⏱ Duration: 2.0s",
            "🕒 Running: 25/12/2026 17:31", "📁 Output:\ndraft.xlsx",
            "📝 Summary:\nabc",
        ):
            self.assertIn(expected, body)
        self.assertNotIn("📡 Streaming:", body)

        now[0] = 5.0
        self.assertTrue(client.stream("TASK-R", "def"))
        body = calls[-1][1]["text"][0]
        for expected in (
            "📊 Status: RUNNING", "📈 Progress: 50%", "⏱ Duration: 5.0s",
            "🕒 Running: 25/12/2026 17:32", "📁 Output:\ndraft.xlsx",
            "📝 Summary:\nabcdef",
        ):
            self.assertIn(expected, body)
        self.assertNotIn("📡 Streaming:", body)

        # A status update that carries no stream text keeps the live preview.
        now[0] = 6.0
        self.assertTrue(client.notify(_notification(
            task_id="TASK-R", status=NotificationStatus.RUNNING, progress=75,
            duration=4.0, timestamp=datetime(2026, 12, 25, 17, 32),
            output="final.xlsx", summary="Sắp xong", stream_text="",
        )))
        body = calls[-1][1]["text"][0]
        for expected in (
            "📈 Progress: 75%", "⏱ Duration: 4.0s", "📁 Output:\nfinal.xlsx",
            "📝 Summary:\nabcdef",
        ):
            self.assertIn(expected, body)
        self.assertNotIn("📡 Streaming:", body)

    def test_send_message_skips_duplicate_after_completed_telegram_card(self) -> None:
        calls: list[tuple[str, dict]] = []
        edit_ok = [True]

        def opener(request, *, timeout):
            method = str(request.full_url).rsplit("/", 1)[-1]
            body = parse_qs(request.data.decode("utf-8"))
            calls.append((method, body))
            if method == "sendMessage":
                return _Response(b'{"ok": true, "result": {"message_id": 81}}')
            if edit_ok[0]:
                return _Response(b'{"ok": true, "result": true}')
            return _Response(b'{"ok": false}')

        client = TelegramClient(self._settings(), opener, clock=lambda: 0.0)
        answer = "Giá vàng hôm nay là 85 triệu."
        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.STARTED, progress=0,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.COMPLETED, progress=100,
            output="N/A", summary=answer, stream_text=answer,
        )))
        card = calls[-1][1]["text"][0]
        self.assertNotIn("📁 Output:", card)
        self.assertNotIn("📡 Streaming:", card)
        self.assertIn(answer, card)
        before_reply = len(calls)
        self.assertTrue(client.send_message(answer))
        self.assertEqual(len(calls), before_reply)
        # Consumed after one match: a subsequent identical send delivers normally.
        self.assertTrue(client.send_message(answer))
        self.assertEqual(len(calls), before_reply + 1)

        # Truncated summary (> 500 chars) never suppresses the full reply.
        full = "B" * 600
        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.COMPLETED, progress=100,
            summary=full[:500], stream_text=full,
        )))
        before_full = len(calls)
        self.assertTrue(client.send_message(full))
        self.assertEqual(len(calls), before_full + 1)

        # Failed completed edit never suppresses the reply.
        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.STARTED, progress=0,
        )))
        edit_ok[0] = False
        self.assertFalse(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.COMPLETED, progress=100,
            summary=answer,
        )))
        before_fail_reply = len(calls)
        self.assertTrue(client.send_message(answer))
        self.assertEqual(len(calls), before_fail_reply + 1)

        # Non-telegram task completions and alerts/cancelled runs never suppress replies.
        edit_ok[0] = True
        self.assertTrue(client.notify(_notification(
            task_id="desktop-1", status=NotificationStatus.COMPLETED, progress=100,
            summary=answer,
        )))
        before_desktop_reply = len(calls)
        self.assertTrue(client.send_message(answer))
        self.assertEqual(len(calls), before_desktop_reply + 1)

        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.COMPLETED, progress=100,
            summary=answer,
        )))
        self.assertTrue(client.alert(_alert(task_id="telegram:42")))
        before_alert_reply = len(calls)
        self.assertTrue(client.send_message(answer))
        self.assertEqual(len(calls), before_alert_reply + 1)

        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.COMPLETED, progress=100,
            summary=answer,
        )))
        self.assertTrue(client.notify(_notification(
            task_id="telegram:42", status=NotificationStatus.CANCELLED, progress=0,
        )))
        before_cancel_reply = len(calls)
        self.assertTrue(client.send_message(answer))
        self.assertEqual(len(calls), before_cancel_reply + 1)


class BootstrapNotifierTests(unittest.TestCase):
    def test_builder_requires_enabled_and_credentials(self) -> None:
        self.assertIsNone(_create_telegram_notifier(TelegramSettings(False, "t", "c", 5)))
        self.assertIsNone(_create_telegram_notifier(TelegramSettings(True, "", "c", 5)))
        self.assertIsInstance(
            _create_telegram_notifier(TelegramSettings(True, "t", "c", 5)),
            TelegramClient,
        )


class LifecycleNotifierTests(unittest.TestCase):
    def _notifier(self, port=None, **overrides) -> LifecycleNotifier:
        values = {
            "model": "Qwen3-8B-Q4_K_M",
            "clock": lambda: SAMPLE_TIME,
            "alert_id_factory": lambda: "ALT-FIXED1",
        }
        values.update(overrides)
        return LifecycleNotifier(port, **values)

    def test_model_description_and_alert_id_helpers(self) -> None:
        self.assertEqual(model_description(None), "unknown")
        self.assertEqual(model_description(SimpleNamespace(llm=None)), "unknown")
        self.assertEqual(
            model_description(SimpleNamespace(llm=SimpleNamespace(model_description=""))),
            "unknown",
        )
        self.assertEqual(
            model_description(SimpleNamespace(llm=SimpleNamespace(model_description="Qwen3-8B"))),
            "Qwen3-8B",
        )
        self.assertRegex(new_alert_id(), r"^ALT-[0-9A-F]{8}$")

    def test_status_fields_defaults_and_overrides(self) -> None:
        port = _RecordingPort()
        notifier = self._notifier(port)
        notifier.status(
            status=NotificationStatus.STARTED,
            task_id="",
            task="   ",
            duration_seconds=-3,
        )
        first = port.notifications[-1]
        self.assertEqual(first.task_id, "unknown")
        self.assertEqual(first.task_name, "N/A")
        self.assertEqual(first.duration, 0.0)
        self.assertEqual(first.progress, 0)
        self.assertEqual(first.output, "N/A")
        self.assertEqual(first.summary, "Bắt đầu xử lý nhiệm vụ.")
        self.assertEqual(first.agent_name, DEFAULT_AGENT_NAME)
        self.assertEqual(first.model, "Qwen3-8B-Q4_K_M")
        self.assertEqual(first.timestamp, SAMPLE_TIME)

        long_task = "  " + "x" * 200 + "  "
        notifier.status(
            status=NotificationStatus.PAUSED,
            task_id="task-9",
            task=long_task,
            duration_seconds=4.25,
            progress=77,
            output="out.txt",
            summary="custom",
        )
        second = port.notifications[-1]
        self.assertEqual(len(second.task_name), 160)
        self.assertEqual(second.progress, 77)
        self.assertEqual(second.output, "out.txt")
        self.assertEqual(second.summary, "custom")
        self.assertEqual(second.duration, 4.25)

        bare = self._notifier(port, model="")
        bare.status(status=NotificationStatus.RUNNING, task_id="t", task="do it")
        self.assertEqual(port.notifications[-1].model, "unknown")
        self.assertEqual(port.notifications[-1].progress, 25)

        no_port = self._notifier(None)
        with self.assertNoLogs("ai_assistant.agents.notifications", level="WARNING"):
            no_port.status(status=NotificationStatus.WAITING, task_id="t", task="do it")
            no_port.alert(task_id="t", error=RuntimeError("x"))

    def test_completed_extracts_answer_outputs_and_truncates(self) -> None:
        port = _RecordingPort()
        notifier = self._notifier(port)
        steps = [
            "not-a-step",
            {"type": "plan"},
            {"type": "tool_result", "result": "not-a-dict"},
            {"type": "tool_result", "result": {"path": None, "file": "  ", "output": " "}},
            {"type": "tool_result", "result": {"path": "a.txt", "file": "b.txt"}},
            {"type": "tool_result", "result": {"output": "c.txt"}},
            {"type": "tool_result", "result": {"path": "a.txt"}},
            {"type": "final_answer", "content": "   "},
            {"type": "final_answer", "content": "  Final answer  "},
        ]
        notifier.completed(task_id="task-1", task="analyze", duration_seconds=2.5, steps=steps)
        completed = port.notifications[-1]
        self.assertEqual(completed.status, NotificationStatus.COMPLETED)
        self.assertEqual(completed.progress, 100)
        self.assertEqual(completed.output, "a.txt, b.txt, c.txt")
        self.assertEqual(completed.summary, "Final answer")

        notifier.completed(
            task_id="task-2", task="analyze", duration_seconds=1.0,
            steps=[{"type": "final_answer", "content": "y" * 700}],
        )
        self.assertEqual(len(port.notifications[-1].summary), 500)
        self.assertEqual(port.notifications[-1].output, "N/A")

        notifier.completed(task_id="task-3", task="analyze", duration_seconds=1.0, steps=None)
        self.assertEqual(port.notifications[-1].summary, "Đã hoàn thành nhiệm vụ.")
        self.assertEqual(port.notifications[-1].output, "N/A")

    def test_final_answer_edge_cases(self) -> None:
        port = _RecordingPort()
        notifier = self._notifier(port)
        cases = [
            [None, "x", {"type": "final_answer", "content": 42},
             {"type": "final_answer", "content": " "}],
            [{"type": "step_answer", "content": "wrong kind"}],
        ]
        for steps in cases:
            notifier.completed(task_id="t", task="x", duration_seconds=0.0, steps=steps)
            self.assertEqual(port.notifications[-1].summary, "Đã hoàn thành nhiệm vụ.")

    def test_error_classification_variants(self) -> None:
        self.assertEqual(classify_error(TimeoutError("slow")), (
            "MODEL_TIMEOUT", AlertSeverity.ERROR, "Local LLM",
            ("Kiểm tra llama-server.", "Kiểm tra CPU/RAM.", "Khởi động lại nhiệm vụ."),
        ))
        self.assertEqual(classify_error(RuntimeError("request TIMEOUT"))[0], "MODEL_TIMEOUT")
        connection = classify_error(ConnectionError("down"))
        self.assertEqual(connection[:3], ("CONNECTION_ERROR", AlertSeverity.ERROR, "Runtime"))
        self.assertEqual(len(connection[3]), 2)
        self.assertEqual(classify_error(OSError("io"))[0], "CONNECTION_ERROR")
        generic = classify_error(ValueError("bad"))
        self.assertEqual(generic[:3], ("VALUEERROR", AlertSeverity.ERROR, "Agent runtime"))
        self.assertEqual(generic[3], ("Kiểm tra log hệ thống.", "Khởi động lại nhiệm vụ."))

    def test_alert_defaults_and_overrides(self) -> None:
        port = _RecordingPort()
        notifier = self._notifier(port)
        notifier.alert(task_id="", error=TimeoutError("timeout"))
        default = port.alerts[-1]
        self.assertEqual(default.alert_id, "ALT-FIXED1")
        self.assertEqual(default.agent_name, DEFAULT_AGENT_NAME)
        self.assertEqual(default.task_id, "unknown")
        self.assertEqual(default.severity, AlertSeverity.ERROR)
        self.assertEqual(default.error_type, "MODEL_TIMEOUT")
        self.assertEqual(default.component, "Local LLM")
        self.assertEqual(default.error_message, "timeout")
        self.assertEqual(default.retry_count, 0)
        self.assertEqual(default.retry_limit, 3)
        self.assertEqual(len(default.suggested_action), 3)
        self.assertTrue(default.action_required)
        self.assertEqual(default.timestamp, SAMPLE_TIME)

        notifier.alert(
            task_id="task-2",
            error=ValueError("bad"),
            severity=AlertSeverity.INFO,
            error_type="CUSTOM",
            component="Comp",
            retry_count=2,
            retry_limit=5,
            suggested_action=["A", "B"],
        )
        info = port.alerts[-1]
        self.assertEqual(info.severity, AlertSeverity.INFO)
        self.assertEqual((info.error_type, info.component), ("CUSTOM", "Comp"))
        self.assertEqual((info.retry_count, info.retry_limit), (2, 5))
        self.assertEqual(tuple(info.suggested_action), ("A", "B"))
        self.assertFalse(info.action_required)

        notifier.alert(task_id="task-3", error=ValueError("bad"),
                       severity=AlertSeverity.WARNING)
        self.assertFalse(port.alerts[-1].action_required)
        notifier.alert(task_id="task-4", error=ValueError("bad"),
                       severity=AlertSeverity.CRITICAL)
        self.assertTrue(port.alerts[-1].action_required)
        notifier.alert(task_id="task-5", error=ValueError("bad"),
                       severity=AlertSeverity.ERROR, action_required=False)
        self.assertFalse(port.alerts[-1].action_required)
        notifier.alert(task_id="task-6", error=ValueError("bad"),
                       severity=AlertSeverity.INFO, action_required=True)
        self.assertTrue(port.alerts[-1].action_required)

    def test_delivery_failures_are_contained_and_logged(self) -> None:
        notifier = self._notifier(_RecordingPort(fail=True))
        with self.assertLogs("ai_assistant.agents.notifications", level="WARNING") as logs:
            notifier.status(status=NotificationStatus.RUNNING, task_id="t", task="x")
            notifier.completed(task_id="t", task="x", duration_seconds=0.0, steps=[])
            notifier.alert(task_id="t", error=RuntimeError("boom"))
            notifier.stream_delta(task_id="t", delta="partial")
        output = "\n".join(logs.output)
        self.assertIn("Agent notification delivery failed", output)
        self.assertIn("Agent alert delivery failed", output)
        self.assertIn("Agent stream notification failed", output)

    def test_stream_delta_accumulates_into_notifications_and_alerts(self) -> None:
        port = _RecordingPort()
        notifier = self._notifier(port)
        notifier.stream_delta(task_id="t", delta="")
        self.assertEqual(port.streams, [])

        notifier.status(task_id="t", status=NotificationStatus.STARTED, task="x")
        notifier.stream_delta(task_id="t", delta="xin ")
        notifier.stream_delta(task_id="t", delta="chào")
        self.assertEqual(port.streams, [("t", "xin "), ("t", "chào")])
        notifier.status(task_id="t", status=NotificationStatus.RUNNING, task="x")
        notifier.status(task_id="t", status=NotificationStatus.WAITING, task="x")
        notifier.completed(task_id="t", task="x", duration_seconds=1.0,
                           steps=[{"type": "final_answer", "content": "done"}])
        self.assertEqual(
            [item.status for item in port.notifications],
            [
                NotificationStatus.STARTED,
                NotificationStatus.RUNNING,
                NotificationStatus.WAITING,
                NotificationStatus.RUNNING,
                NotificationStatus.COMPLETED,
            ],
        )
        self.assertEqual(
            [item.progress for item in port.notifications],
            [0, 25, 50, 75, 100],
        )
        self.assertEqual(port.notifications[-2].stream_text, "xin chào")
        self.assertEqual(port.notifications[-1].stream_text, "xin chào")

        notifier.alert(task_id="t", error=ValueError("boom"))
        self.assertEqual(port.alerts[-1].stream_text, "xin chào")

        notifier.status(task_id="t", status=NotificationStatus.STARTED, task="x")
        self.assertEqual(port.notifications[-1].stream_text, "")
        notifier.alert(task_id="t", error=ValueError("boom"))
        self.assertEqual(port.alerts[-1].stream_text, "")

        disabled = self._notifier(None)
        with self.assertNoLogs("ai_assistant.agents.notifications", level="WARNING"):
            disabled.stream_delta(task_id="t", delta="ignored")
            disabled.stream_delta(task_id="t", delta="")

    def test_context_builds_notifier_with_injected_port_and_model(self) -> None:
        port = _RecordingPort()
        runtime = SimpleNamespace(llm=SimpleNamespace(model_description="Qwen3-8B"))
        ctx = AgentRunContext(llm_runtime=runtime, notifier=port)
        notifier = ctx.lifecycle_notifier()
        notifier.status(status=NotificationStatus.STARTED, task_id="t", task="x")
        self.assertEqual(port.notifications[-1].model, "Qwen3-8B")

        disabled = AgentRunContext().lifecycle_notifier()
        disabled.status(status=NotificationStatus.STARTED, task_id="t", task="x")


class _Runtime:
    llm = SimpleNamespace(model_description="Qwen3-8B-Q4_K_M")

    def model_lease(self):
        return nullcontext()


class ServiceNotificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.port = _RecordingPort()
        self.store = MemoryPendingStore()
        self.lock = threading.Lock()

    def test_agent_service_execute_emits_started_then_running(self) -> None:
        service = AgentService(
            llm_runtime=_Runtime(),
            pending_actions=self.store,
            pending_lock=self.lock,
            notifier=self.port,
        )
        result = {"status": "completed", "steps": [{"type": "final_answer", "content": "ok"}]}
        with patch.object(AgentRunContext, "run", return_value=result):
            out = service.execute(
                AgentExecuteRequest(task="Tóm tắt dữ liệu", session_id="task-1"),
                owner=DEFAULT_MEMORY_OWNER,
            )
        self.assertEqual(out, result)
        self.assertEqual(
            [item.status for item in self.port.notifications],
            [NotificationStatus.STARTED, NotificationStatus.RUNNING],
        )
        started, running = self.port.notifications
        self.assertEqual((started.task_id, started.task_name), ("task-1", "Tóm tắt dữ liệu"))
        self.assertEqual((started.agent_name, started.model), ("AIAgent", "Qwen3-8B-Q4_K_M"))
        self.assertEqual(started.progress, 0)
        self.assertGreaterEqual(running.duration, 0.0)
        self.assertEqual(running.progress, 25)

    def test_agent_service_cancel_emits_cancelled(self) -> None:
        coordinator = TaskCoordinator()
        service = AgentService(
            llm_runtime=_Runtime(),
            pending_actions=self.store,
            pending_lock=self.lock,
            task_coordinator=coordinator,
            notifier=self.port,
        )
        coordinator.start("task-2", task="Hủy tác vụ")
        out = service.cancel(AgentCancelRequest(session_id="task-2"))
        self.assertEqual(out["status"], "cancelled")
        self.assertEqual(len(self.port.notifications), 1)
        cancelled = self.port.notifications[0]
        self.assertEqual(cancelled.status, NotificationStatus.CANCELLED)
        self.assertEqual((cancelled.task_id, cancelled.task_name), ("task-2", "Hủy tác vụ"))

    def _approval_action(self) -> dict:
        return {
            "tool": "read_file",
            "params": {"path": "notes.txt"},
            "session_id": "sess-1",
            "task": "read the notes",
            "messages": [],
            "steps": [{"type": "plan", "content": "step"}],
            "iteration": 2,
            "temperature": 0.3,
            "approval_scope": "scope-1",
        }

    def _approval_service(self) -> ApprovalService:
        return ApprovalService(
            llm_runtime=_Runtime(),
            pending_actions=self.store,
            pending_lock=self.lock,
            notifier=self.port,
        )

    def test_approval_cancelled_before_approval_notifies_cancelled(self) -> None:
        self.store["a-1"] = self._approval_action()
        service = self._approval_service()
        service.task_coordinator.start("sess-1", task="t")
        service.task_coordinator.cancel("sess-1")
        out = service.approve(
            AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
        )
        self.assertEqual(out["status"], "cancelled")
        self.assertEqual(self.port.notifications[-1].status, NotificationStatus.CANCELLED)
        self.assertEqual(self.port.notifications[-1].task_id, "sess-1")

    def test_approval_rejected_notifies_cancelled(self) -> None:
        self.store["a-1"] = self._approval_action()
        out = self._approval_service().approve(
            AgentApproveRequest(action_id="a-1", approved=False, session_id="sess-1")
        )
        self.assertEqual(out["status"], "rejected")
        self.assertEqual(self.port.notifications[-1].status, NotificationStatus.CANCELLED)

    def test_approval_without_graph_emits_running_and_completed(self) -> None:
        self.store["a-1"] = self._approval_action()
        service = self._approval_service()
        service._ctx = replace(service._ctx, local_agent_graph=None)
        out = service.approve(
            AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
        )
        self.assertEqual(out["status"], "completed")
        self.assertEqual(
            [item.status for item in self.port.notifications],
            [
                NotificationStatus.RUNNING,
                NotificationStatus.RUNNING,
                NotificationStatus.COMPLETED,
            ],
        )
        self.assertEqual(
            [item.progress for item in self.port.notifications],
            [50, 75, 100],
        )
        self.assertEqual(self.port.notifications[-1].task_id, "sess-1")
        self.assertEqual(self.port.notifications[-1].task_name, "read the notes")

    def _ui_service(self) -> UIActionService:
        return UIActionService(
            llm_runtime=_Runtime(),
            pending_actions=self.store,
            pending_lock=self.lock,
            notifier=self.port,
        )

    def _ui_action(self, **overrides) -> dict:
        action = {
            "ui_ack": True,
            "params": {"action": "admin.change_avatar"},
            "task": "change avatar",
            "session_id": "sess-2",
            "steps": [{"type": "plan", "content": "step"}],
            "messages": [],
            "next_actions": [],
            "iteration": 1,
            "temperature": 0.3,
            "language": "vi",
        }
        action.update(overrides)
        return action

    def test_ui_action_chain_emits_waiting(self) -> None:
        self.store["r-1"] = self._ui_action(
            next_actions=[{"action": "admin.logout"}, {"action": "admin.login"}],
        )
        out = self._ui_service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        self.assertEqual(out["status"], "pending_ui_action")
        self.assertEqual(self.port.notifications[-1].status, NotificationStatus.WAITING)
        self.assertEqual(self.port.notifications[-1].task_id, "sess-2")

    def test_ui_action_final_success_emits_completed(self) -> None:
        self.store["r-1"] = self._ui_action(messages=[])
        out = self._ui_service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        self.assertEqual(out["status"], "completed")
        completed = self.port.notifications[-1]
        self.assertEqual(completed.status, NotificationStatus.COMPLETED)
        self.assertIn("Đã thực thi admin.change_avatar.", completed.summary)
        self.assertEqual(self.port.alerts, [])

    def test_ui_action_final_failure_emits_alert(self) -> None:
        self.store["r-1"] = self._ui_action(messages=[])
        out = self._ui_service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=False)
        )
        self.assertEqual(out["status"], "failed")
        self.assertEqual(self.port.notifications, [])
        alert = self.port.alerts[-1]
        self.assertEqual(alert.severity, AlertSeverity.ERROR)
        self.assertEqual(alert.error_type, "UI_ACTION_FAILED")
        self.assertEqual(alert.component, "Desktop UI")
        self.assertEqual(alert.task_id, "sess-2")
        self.assertTrue(alert.action_required)
        self.assertIn("admin.change_avatar", alert.error_message)
        self.assertEqual(len(alert.suggested_action), 2)

    def test_ui_action_resume_emits_running(self) -> None:
        self.store["r-1"] = self._ui_action(
            messages=[{"role": "system", "content": "SYS"}],
        )
        service = self._ui_service()
        service._ctx = replace(service._ctx, local_agent_graph=object())
        with patch.object(AgentRunContext, "run", return_value={"status": "completed", "steps": []}):
            out = service.ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
            )
        self.assertEqual(out["status"], "completed")
        self.assertEqual(
            [item.status for item in self.port.notifications],
            [NotificationStatus.RUNNING],
        )
        self.assertEqual(self.port.notifications[0].progress, 50)


class _RunSpan:
    def __init__(self, *args, **kwargs) -> None:
        self.ctx = {"outputs": {}}

    def __enter__(self) -> dict:
        return self.ctx

    def __exit__(self, *args) -> bool:
        return False


class _FakeCoordinator:
    def __init__(self, *, cancelled: bool = False) -> None:
        self.cancelled = cancelled
        self.calls: list[tuple[str, dict]] = []

    def is_cancelled(self, session_id: str) -> bool:
        return self.cancelled

    def update(self, session_id: str, **metadata) -> None:
        self.calls.append(("update", metadata))

    def finish(self, session_id: str, **metadata) -> None:
        self.calls.append(("finish", metadata))


class _RunnerGraph:
    result: dict = {}
    error: BaseException | None = None

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def run(self, *args, **kwargs):
        if self.error is not None:
            raise self.error
        return dict(self.result)


class RunnerNotificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.port = _RecordingPort()
        self.coordinator = _FakeCoordinator()
        self.notifier = LifecycleNotifier(
            self.port,
            model="Qwen3-8B-Q4_K_M",
            clock=lambda: SAMPLE_TIME,
            alert_id_factory=lambda: "ALT-RUNNER1",
        )

    def _deps(self) -> RunDeps:
        return RunDeps(
            llm_runtime=None,
            backend_mode_fn=lambda: "openai",
            openai_compatible_fn=lambda messages, **kwargs: {},
            record_token_usage_fn=lambda i, o: None,
            tool_registry=SimpleNamespace(
                get_openai_tools=lambda: [],
                grammar="{}",
                models={},
                get_all=lambda: [],
                get=lambda name: None,
            ),
            pending_actions={},
            pending_lock=threading.Lock(),
            task_coordinator=self.coordinator,
            delegate_fn=lambda task, session_id, tool_name, params, prefer_code: SimpleNamespace(
                specialist=SimpleNamespace(value="code"),
                remote_endpoint=None,
                idempotency_key="ik-1",
            ),
            authorise_delegation_fn=lambda delegation, needs_approval: (True, ""),
            verify_result_fn=lambda delegation, result: {"passed": True, "reason": "ok"},
            reflect_result_fn=lambda delegation, result, verification: {
                "passed": True, "reason": "ok",
            },
            audit_agent_fn=lambda *args, **kwargs: None,
            record_tool_fn=lambda tool, ok, duration: None,
            record_schema_error_fn=lambda tool: None,
            span_fn=lambda *args, **kwargs: _RunSpan(),
            is_coding_task_fn=lambda task: False,
            save_pending_fn=lambda: None,
            local_agent_graph=_RunnerGraph,
            lifecycle_notifier=self.notifier,
        )

    def _run(self, *, result: dict | None = None, error: BaseException | None = None) -> dict:
        _RunnerGraph.result = result or {}
        _RunnerGraph.error = error
        return run_langgraph_agent(
            deps=self._deps(),
            system_prompt="sys",
            task="do the thing",
            session_id="session-1",
            temperature=0.3,
            language="vi",
            request_started=time.monotonic(),
            owner="tenant-a",
        )

    def test_completed_run_emits_completed_notification(self) -> None:
        out = self._run(result={
            "steps": [
                {"type": "tool_result", "tool": "read_file",
                 "result": {"path": "reports/out.xlsx"}},
                {"type": "final_answer", "content": "Đã xong"},
            ],
            "messages": [],
            "iteration": 2,
            "pending_tool": None,
            "cancelled": False,
        })
        self.assertEqual(out["status"], "completed")
        self.assertEqual(
            [item.status for item in self.port.notifications],
            [
                NotificationStatus.RUNNING,
                NotificationStatus.RUNNING,
                NotificationStatus.COMPLETED,
            ],
        )
        self.assertEqual(
            [item.progress for item in self.port.notifications],
            [50, 75, 100],
        )
        notification = self.port.notifications[-1]
        self.assertEqual(notification.status, NotificationStatus.COMPLETED)
        self.assertEqual(notification.task_id, "session-1")
        self.assertEqual(notification.task_name, "do the thing")
        self.assertEqual(notification.model, "Qwen3-8B-Q4_K_M")
        self.assertEqual(notification.progress, 100)
        self.assertEqual(notification.output, "reports/out.xlsx")
        self.assertEqual(notification.summary, "Đã xong")
        self.assertGreaterEqual(notification.duration, 0.0)
        self.assertEqual(self.port.alerts, [])
        self.assertEqual(self.coordinator.calls[-1], ("finish", {
            "success": True, "iterations": 2,
        }))

    def test_parked_approval_emits_waiting_notification(self) -> None:
        out = self._run(result={
            "steps": [{"type": "plan"}],
            "messages": [],
            "iteration": 1,
            "pending_tool": {
                "tool": "read_file",
                "params": {"path": "a.txt"},
                "ui_ack": False,
                "approval_scope": "scope-1",
            },
            "cancelled": False,
        })
        self.assertEqual(out["status"], "pending_approval")
        self.assertEqual(
            [item.status for item in self.port.notifications],
            [NotificationStatus.RUNNING, NotificationStatus.WAITING],
        )
        self.assertEqual(
            [item.progress for item in self.port.notifications],
            [50, 50],
        )
        self.assertEqual(self.port.notifications[-1].progress, 50)
        self.assertEqual(self.coordinator.calls[-1][0], "update")

    def test_parked_cancelled_and_terminal_cancelled_emit_cancelled(self) -> None:
        parked = self._run(result={
            "steps": [],
            "messages": [],
            "iteration": 1,
            "pending_tool": {
                "tool": "application_action",
                "params": {"action": "admin.change_avatar", "request_id": "r-1"},
                "ui_ack": True,
            },
            "cancelled": True,
        })
        self.assertEqual(parked["status"], "pending_ui_action")
        self.assertEqual(self.port.notifications[-1].status, NotificationStatus.CANCELLED)
        self.assertEqual(
            [item.progress for item in self.port.notifications],
            [50, 0],
        )

        self.port.notifications.clear()
        terminal = self._run(result={
            "steps": [],
            "messages": [],
            "iteration": 0,
            "pending_tool": None,
            "cancelled": True,
        })
        self.assertEqual(terminal["status"], "cancelled")
        self.assertEqual(self.port.notifications[-1].status, NotificationStatus.CANCELLED)
        self.assertEqual(self.port.notifications[-1].progress, 0)
        self.assertEqual(
            [item.progress for item in self.port.notifications],
            [50, 0],
        )

    def test_graph_failure_emits_alert_and_reraises(self) -> None:
        with self.assertRaises(TimeoutError):
            self._run(error=TimeoutError("LLM response timeout after 120s."))
        self.assertEqual(len(self.port.notifications), 1)
        self.assertEqual(self.port.notifications[0].status, NotificationStatus.RUNNING)
        self.assertEqual(self.port.notifications[0].progress, 50)
        self.assertEqual(len(self.port.alerts), 1)
        alert = self.port.alerts[0]
        self.assertEqual(alert.alert_id, "ALT-RUNNER1")
        self.assertEqual(alert.task_id, "session-1")
        self.assertEqual(alert.severity, AlertSeverity.ERROR)
        self.assertEqual(alert.error_type, "MODEL_TIMEOUT")
        self.assertEqual(alert.error_message, "LLM response timeout after 120s.")
        self.assertEqual(alert.component, "Local LLM")
        self.assertEqual(len(alert.suggested_action), 3)
        self.assertTrue(alert.action_required)
        self.assertEqual(self.coordinator.calls[-1][0], "finish")

    def test_cancelled_graph_exception_emits_cancelled_not_alert(self) -> None:
        self.coordinator.cancelled = True
        with self.assertRaises(RuntimeError):
            self._run(error=RuntimeError("stop"))
        self.assertEqual(self.port.alerts, [])
        self.assertEqual(
            [item.status for item in self.port.notifications],
            [NotificationStatus.RUNNING, NotificationStatus.CANCELLED],
        )
        self.assertEqual(
            [item.progress for item in self.port.notifications],
            [50, 0],
        )


if __name__ == "__main__":
    unittest.main()

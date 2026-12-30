"""Unit tests for Slack notifications, alerts and multi-channel fan-out (ADR 0067)."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import unittest
from datetime import datetime
from typing import Any
from urllib.error import HTTPError, URLError

from ai_assistant.adapters.slack import (
    SLACK_API_BASE,
    SLACK_MAX_MESSAGE_LENGTH,
    SlackClient,
    escape_slack_text,
    split_slack_message,
    verify_slack_signature,
)
from ai_assistant.agents.notifications import CompositeNotifier
from ai_assistant.bootstrap.server import _combine_notifiers, _create_slack_notifier
from ai_assistant.domain.notifications import (
    AgentAlert,
    AgentNotification,
    AlertSeverity,
    NotificationStatus,
    format_alert,
    format_notification,
)
from ai_assistant.settings import SlackSettings, slack_settings

BOT_TOKEN = "xoxb-secret-bot-token"
APP_TOKEN = "xapp-secret-app-token"
SIGNING_SECRET = "slack-signing-secret"
CHANNEL_ID = "C0TESTCHAN"
SAMPLE_TIME = datetime(2026, 12, 26, 11, 30)


def _settings(**overrides: Any) -> SlackSettings:
    values: dict[str, Any] = {
        "enabled": True,
        "bot_token": BOT_TOKEN,
        "app_token": APP_TOKEN,
        "signing_secret": SIGNING_SECRET,
        "channel_id": CHANNEL_ID,
        "timeout_seconds": 10,
    }
    values.update(overrides)
    return SlackSettings(**values)


def _notification(**overrides: Any) -> AgentNotification:
    values: dict[str, Any] = {
        "task_id": "task-1",
        "agent_name": "AIAgent",
        "task_name": "Kiểm tra Slack",
        "status": NotificationStatus.STARTED,
        "duration": 0.0,
        "timestamp": SAMPLE_TIME,
        "model": "Qwen3-8B",
        "progress": 0,
        "output": "N/A",
        "summary": "Bắt đầu xử lý.",
    }
    values.update(overrides)
    return AgentNotification(**values)


def _alert(**overrides: Any) -> AgentAlert:
    values: dict[str, Any] = {
        "alert_id": "ALT-0001",
        "agent_name": "AIAgent",
        "task_id": "task-1",
        "severity": AlertSeverity.ERROR,
        "error_type": "MODEL_TIMEOUT",
        "error_message": "Timeout after 30s",
        "component": "Local LLM",
        "retry_count": 1,
        "timestamp": SAMPLE_TIME,
        "suggested_action": ("Kiểm tra server.",),
        "action_required": True,
    }
    values.update(overrides)
    return AgentAlert(**values)


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


def _http_error(code: int, message: str, headers: dict[str, str] | None = None) -> HTTPError:
    return HTTPError(
        f"{SLACK_API_BASE}/chat.postMessage",
        code,
        message,
        headers or {},  # type: ignore[arg-type]
        io.BytesIO(b""),
    )


def _sign(secret: str, timestamp: str, body: bytes) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        f"v0:{timestamp}:".encode("utf-8") + body,
        hashlib.sha256,
    ).hexdigest()
    return f"v0={digest}"


class _RecordingPort:
    def __init__(self, result: bool = True, fail: bool = False) -> None:
        self.events: list[tuple[str, object]] = []
        self._result = result
        self._fail = fail

    def notify(self, notification: AgentNotification) -> bool:
        self.events.append(("notify", notification))
        if self._fail:
            msg = "notify boom"
            raise RuntimeError(msg)
        return self._result

    def alert(self, alert: AgentAlert) -> bool:
        self.events.append(("alert", alert))
        if self._fail:
            msg = "alert boom"
            raise RuntimeError(msg)
        return self._result

    def stream(self, task_id: str, delta: str) -> bool:
        self.events.append(("stream", (task_id, delta)))
        if self._fail:
            msg = "stream boom"
            raise RuntimeError(msg)
        return self._result


class SlackSettingsTests(unittest.TestCase):
    def test_from_env_parses_credentials_flags_and_clamps_timeout(self) -> None:
        defaults = slack_settings({})
        self.assertTrue(defaults.enabled)
        self.assertFalse(defaults.configured)
        self.assertFalse(defaults.socket_mode_configured)
        self.assertFalse(defaults.signing_configured)
        self.assertEqual(defaults.timeout_seconds, 10)

        configured = slack_settings({
            "AI_SLACK_ENABLED": "1",
            "SLACK_BOT_TOKEN": f"  {BOT_TOKEN}  ",
            "SLACK_APP_TOKEN": f"  {APP_TOKEN}  ",
            "SLACK_SIGNING_SECRET": f"  {SIGNING_SECRET}  ",
            "SLACK_CHANNEL_ID": f"  {CHANNEL_ID}  ",
            "AI_SLACK_TIMEOUT": "99",
        })
        self.assertTrue(configured.configured)
        self.assertTrue(configured.socket_mode_configured)
        self.assertTrue(configured.signing_configured)
        self.assertEqual(configured.bot_token, BOT_TOKEN)
        self.assertEqual(configured.app_token, APP_TOKEN)
        self.assertEqual(configured.signing_secret, SIGNING_SECRET)
        self.assertEqual(configured.channel_id, CHANNEL_ID)
        self.assertEqual(configured.timeout_seconds, 30)

        disabled = slack_settings({
            "AI_SLACK_ENABLED": "0",
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_CHANNEL_ID": CHANNEL_ID,
            "AI_SLACK_TIMEOUT": "0",
        })
        self.assertFalse(disabled.configured)
        self.assertEqual(disabled.timeout_seconds, 1)


class SlackHelpersTests(unittest.TestCase):
    def test_escape_slack_text_escapes_control_characters(self) -> None:
        raw = "a & b <@U123> <!channel> ✅"
        self.assertEqual(
            escape_slack_text(raw),
            "a &amp; b &lt;@U123&gt; &lt;!channel&gt; ✅",
        )

    def test_split_slack_message_boundaries_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            split_slack_message("abc", limit=0)
        self.assertEqual(split_slack_message(""), [])
        self.assertEqual(split_slack_message("hello", limit=10), ["hello"])

        newline_text = "alpha\nbeta\ngamma"
        chunks = split_slack_message(newline_text, limit=11)
        self.assertEqual("".join(chunks), newline_text)
        self.assertEqual(chunks, ["alpha\nbeta", "\ngamma"])

        space_text = "word1 word2 word3"
        chunks = split_slack_message(space_text, limit=12)
        self.assertEqual("".join(chunks), space_text)
        self.assertEqual(chunks, ["word1 word2", " word3"])

        hard_text = "abcdefghij"
        chunks = split_slack_message(hard_text, limit=4)
        self.assertEqual("".join(chunks), hard_text)
        self.assertEqual(chunks, ["abcd", "efgh", "ij"])

        self.assertEqual(SLACK_MAX_MESSAGE_LENGTH, 4000)

    def test_verify_slack_signature_checks_secret_timestamp_and_hmac(self) -> None:
        body = b'{"event":{"text":"hi"}}'
        ts = "1700000000"
        sig = _sign(SIGNING_SECRET, ts, body)
        self.assertTrue(verify_slack_signature(SIGNING_SECRET, ts, body, sig, now=1700000010))
        self.assertFalse(verify_slack_signature("", ts, body, sig, now=1700000010))
        self.assertFalse(verify_slack_signature(SIGNING_SECRET, "", body, sig, now=1700000010))
        self.assertFalse(verify_slack_signature(SIGNING_SECRET, ts, body, "", now=1700000010))
        self.assertFalse(verify_slack_signature(SIGNING_SECRET, "bad", body, sig, now=1700000010))
        self.assertFalse(verify_slack_signature(SIGNING_SECRET, ts, body, sig, now=1700000400))
        self.assertFalse(verify_slack_signature(SIGNING_SECRET, ts, body, "v0=wrong", now=1700000010))


class SlackClientTests(unittest.TestCase):
    def _make_client(
        self,
        responses: list[Any],
        *,
        settings: SlackSettings | None = None,
        now: list[float] | None = None,
    ) -> tuple[SlackClient, list[tuple[str, dict[str, Any], dict[str, str]]], list[float], list[float]]:
        calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        sleeps: list[float] = []
        queue = list(responses)
        current_time = now if now is not None else [0.0]

        def opener(request: Any, timeout: int) -> Any:
            self.assertEqual(timeout, (settings or _settings()).timeout_seconds)
            body = json.loads(request.data.decode("utf-8"))
            headers = {k.lower(): v for k, v in request.header_items()}
            calls.append((request.full_url, body, headers))
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        client = SlackClient(
            settings or _settings(),
            opener,
            clock=lambda: current_time[0],
            wall_clock=lambda: SAMPLE_TIME,
            sleep=sleeps.append,
        )
        return client, calls, sleeps, current_time

    def test_unconfigured_client_skips_network_and_redirect_is_blocked(self) -> None:
        client, calls, _, _ = self._make_client([], settings=_settings(bot_token=""))
        with self.assertLogs("ai_assistant.adapters.slack", level="INFO") as logs:
            self.assertFalse(client.notify(_notification()))
        self.assertEqual(calls, [])
        self.assertIn("not configured", "\n".join(logs.output))

        empty_ch, calls_empty, _, _ = self._make_client([], settings=_settings(channel_id=""))
        with self.assertLogs("ai_assistant.adapters.slack", level="INFO"):
            self.assertFalse(empty_ch.notify(_notification()))
        self.assertEqual(calls_empty, [])

        from ai_assistant.adapters.http_policy import NoRedirect

        handlers = SlackClient(_settings())._open.__self__.handlers
        handler = next(h for h in handlers if isinstance(h, NoRedirect))
        self.assertIsNone(
            handler.redirect_request(object(), None, 302, "Found", {}, "https://evil"),
        )

    def test_notify_sends_updates_in_place_and_releases_on_terminal(self) -> None:
        client, calls, _, now = self._make_client([
            _Response(b'{"ok": true, "ts": "100.1"}'),
            _Response(b'{"ok": true, "ts": "100.1"}'),
            _Response(b'{"ok": true, "ts": "100.1"}'),
            _Response(b'{"ok": true, "ts": "100.2"}'),
        ])
        now[0] = 1.0
        started = _notification(task_id="slack:C1", status=NotificationStatus.STARTED, progress=0)
        self.assertTrue(client.notify(started))
        self.assertEqual(calls[0][0], f"{SLACK_API_BASE}/chat.postMessage")
        self.assertEqual(calls[0][1]["channel"], CHANNEL_ID)
        self.assertFalse(calls[0][1]["mrkdwn"])
        self.assertEqual(calls[0][1]["text"], escape_slack_text(format_notification(started)))
        self.assertEqual(calls[0][2]["authorization"], f"Bearer {BOT_TOKEN}")

        now[0] = 2.0
        running = _notification(
            task_id="slack:C1", status=NotificationStatus.RUNNING, progress=50, stream_text="hi <@U1>",
        )
        self.assertTrue(client.notify(running))
        self.assertEqual(calls[1][0], f"{SLACK_API_BASE}/chat.update")
        self.assertEqual(calls[1][1]["ts"], "100.1")
        self.assertIn("&lt;@U1&gt;", calls[1][1]["text"])

        now[0] = 3.0
        completed = _notification(
            task_id="slack:C1", status=NotificationStatus.COMPLETED, progress=100, summary="Done!",
        )
        self.assertTrue(client.notify(completed))
        self.assertEqual(calls[2][0], f"{SLACK_API_BASE}/chat.update")
        # Tracked message released; next update sends fresh message.
        self.assertTrue(client.notify(started))
        self.assertEqual(calls[3][0], f"{SLACK_API_BASE}/chat.postMessage")

    def test_started_resets_stale_tracker_and_cancelled_clears_delivered_summary(self) -> None:
        client, calls, _, _ = self._make_client([
            _Response(b'{"ok": true, "ts": "10.1"}'),
            _Response(b'{"ok": true, "ts": "10.2"}'),
            _Response(b'{"ok": true, "ts": "10.3"}'),
            _Response(b'{"ok": true, "ts": "10.4"}'),
            _Response(b'{"ok": true, "ts": "10.5"}'),
            _Response(b'{"ok": true, "ts": "10.6"}'),
        ])
        self.assertTrue(client.notify(_notification(task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.STARTED)))
        self.assertTrue(client.notify(_notification(task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.STARTED)))
        self.assertEqual(calls[1][0], f"{SLACK_API_BASE}/chat.postMessage")

        self.assertTrue(client.notify(_notification(
            task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.COMPLETED, progress=100, summary="Exact answer",
        )))
        # Non-tracked COMPLETED records summary.
        self.assertTrue(client.notify(_notification(
            task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.COMPLETED, progress=100, summary="Fresh answer",
        )))
        # Cancelled clears delivered summary, so send_message delivers normally.
        self.assertTrue(client.notify(_notification(
            task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.CANCELLED, progress=0,
        )))
        self.assertTrue(client.send_message("Fresh answer"))
        self.assertEqual(calls[-1][0], f"{SLACK_API_BASE}/chat.postMessage")

    def test_notify_missing_ts_and_failed_initial_send(self) -> None:
        client, _calls, _, _ = self._make_client([
            _Response(b'{"ok": false, "error": "channel_not_found"}'),
            _Response(b'{"ok": true, "ts": "   "}'),
            _Response(b'{"ok": true, "ts": "20.1"}'),
        ])
        with self.assertLogs("ai_assistant.adapters.slack", level="WARNING"):
            self.assertFalse(client.notify(_notification()))
        self.assertTrue(client.notify(_notification(task_id="t1")))
        self.assertEqual(client._tracked, {})
        self.assertTrue(client.notify(_notification(task_id="t1", status=NotificationStatus.COMPLETED, summary="ok")))

    def test_notify_preserves_stream_text_and_alert_carries_it_over(self) -> None:
        client, calls, _, now = self._make_client([
            _Response(b'{"ok": true, "ts": "50.1"}'),
            _Response(b'{"ok": true, "ts": "50.1"}'),
            _Response(b'{"ok": true, "ts": "50.2"}'),
        ])
        now[0] = 1.0
        self.assertTrue(client.notify(_notification(task_id=f"slack:{CHANNEL_ID}")))
        now[0] = 2.0
        self.assertTrue(client.stream(f"slack:{CHANNEL_ID}", "partial "))
        now[0] = 2.5
        self.assertTrue(client.notify(_notification(task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.RUNNING, progress=50)))
        self.assertIn("partial ", calls[1][1]["text"])

        alert = _alert(task_id=f"slack:{CHANNEL_ID}")
        self.assertTrue(client.alert(alert))
        self.assertEqual(calls[2][0], f"{SLACK_API_BASE}/chat.postMessage")
        self.assertIn("partial ", calls[2][1]["text"])
        self.assertIn(escape_slack_text(format_alert(alert).splitlines()[0]), calls[2][1]["text"])

    def test_alert_without_tracked_message(self) -> None:
        client, calls, _, _ = self._make_client([_Response(b'{"ok": true, "ts": "60.1"}')])
        self.assertTrue(client.alert(_alert(task_id="plain-task")))
        self.assertEqual(calls[0][0], f"{SLACK_API_BASE}/chat.postMessage")

    def test_stream_throttling_update_stale_tracker_and_failure(self) -> None:
        client, calls, _, now = self._make_client([
            _Response(b'{"ok": true, "ts": "70.1"}'),
            _Response(b'{"ok": true, "ts": "70.1"}'),
            _Response(b'{"ok": false, "error": "cant_update_message"}'),
        ])
        self.assertTrue(client.stream("missing", ""))
        self.assertFalse(client.stream("missing", "abc"))
        now[0] = 10.0
        self.assertTrue(client.notify(_notification(task_id="t70")))
        # Throttled merge (11.0 - 10.0 < 3.0)
        now[0] = 11.0
        self.assertTrue(client.stream("t70", "hello "))
        self.assertEqual(len(calls), 1)
        # Allowed edit (14.0 - 10.0 >= 3.0)
        now[0] = 14.0
        self.assertTrue(client.stream("t70", "world"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0], f"{SLACK_API_BASE}/chat.update")
        self.assertIn("hello world", calls[1][1]["text"])
        # Failed edit keeps merged text without advancing last_edit_at
        now[0] = 18.0
        with self.assertLogs("ai_assistant.adapters.slack", level="WARNING"):
            self.assertFalse(client.stream("t70", "!"))
        self.assertEqual(client._tracked[("t70", CHANNEL_ID)].stream_text, "hello world!")
        self.assertEqual(client._tracked[("t70", CHANNEL_ID)].last_edit_at, 14.0)

    def test_stream_skips_state_write_when_tracker_was_replaced_or_removed(self) -> None:
        from ai_assistant.adapters.slack import _TrackedSlackMessage

        def replace_tracker(request: Any, timeout: int) -> _Response:
            del request, timeout
            client._tracked[("t80", CHANNEL_ID)] = _TrackedSlackMessage(
                ts="80.2",
                notification=_notification(task_id="t80"),
                stream_text="newer",
                last_edit_at=20.0,
                recorded_at=20.0,
            )
            return _Response(b'{"ok": true, "ts": "80.1"}')

        client = SlackClient(
            _settings(),
            replace_tracker,
            clock=lambda: 10.0,
            wall_clock=lambda: SAMPLE_TIME,
        )
        client._tracked[("t80", CHANNEL_ID)] = _TrackedSlackMessage(
            ts="80.1",
            notification=_notification(task_id="t80"),
            stream_text="old",
            last_edit_at=0.0,
            recorded_at=0.0,
        )
        self.assertTrue(client.stream("t80", " delta"))
        self.assertEqual(client._tracked[("t80", CHANNEL_ID)].stream_text, "newer")

    def test_send_message_dedupes_completed_summary_and_chunks_long_reply(self) -> None:
        client, calls, _, _ = self._make_client([
            _Response(b'{"ok": true, "ts": "90.1"}'),
            _Response(b'{"ok": true, "ts": "90.2"}'),
            _Response(b'{"ok": true, "ts": "90.3"}'),
        ])
        self.assertTrue(client.notify(_notification(
            task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.COMPLETED, progress=100, summary="Same text",
        )))
        self.assertTrue(client.send_message("  Same text  ", channel_id=CHANNEL_ID))
        self.assertEqual(len(calls), 1)

        long_reply = "A" * 4005
        self.assertTrue(client.send_message(long_reply))
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1][1]["text"] + calls[2][1]["text"], long_reply)

    def test_rate_limit_retries_once_and_stream_defers_without_blocking(self) -> None:
        client, calls, sleeps, now = self._make_client([
            _http_error(429, "Too Many Requests", {"Retry-After": "45"}),
            _Response(b'{"ok": true, "ts": "110.1"}'),
            _http_error(429, "Too Many Requests", {"Retry-After": "bad"}),
            _Response(b'{"ok": true, "ts": "110.2"}'),
            _http_error(429, "Too Many Requests", {"Retry-After": "5"}),
            _http_error(429, "Too Many Requests", {"Retry-After": "5"}),
            _http_error(429, "Too Many Requests", {"Retry-After": "5"}),
        ])
        now[0] = 0.0
        self.assertTrue(client.notify(_notification(task_id="rl")))
        self.assertEqual(sleeps, [30.0])
        self.assertEqual(len(calls), 2)

        # Wait path with pre-existing cooldown sleeps remaining first; invalid header uses default 1.0.
        now[0] = 1.0
        self.assertTrue(client.notify(_notification(task_id="rl2")))
        self.assertEqual(sleeps, [30.0, 29.0, 1.0])

        # Stream edit returns immediately on 429 and defers subsequent stream edit during cooldown.
        now[0] = 40.0
        with self.assertLogs("ai_assistant.adapters.slack", level="INFO"):
            self.assertFalse(client.stream("rl", "chunk1 "))
        self.assertTrue(client.stream("rl", "chunk2"))
        self.assertEqual(client._tracked[("rl", CHANNEL_ID)].stream_text, "chunk1 chunk2")

        # Second 429 on non-stream call fails cleanly after one retry.
        now[0] = 50.0
        with self.assertLogs("ai_assistant.adapters.slack", level="WARNING"):
            self.assertFalse(client.alert(_alert(task_id="rl")))

    def test_error_paths_redact_all_secrets_and_skip_empty_secret(self) -> None:
        secret_msg = f"{BOT_TOKEN} {APP_TOKEN} {SIGNING_SECRET}"
        oversized_json = b'{"ok": true, "pad": "' + (b"x" * 65_536) + b'"}'
        client, _calls, _, _ = self._make_client(
            [
                _http_error(500, secret_msg),
                URLError(secret_msg),
                _Response(oversized_json),
                _Response(b"not-json " + secret_msg.encode("utf-8")),
                _Response(b"[]"),
            ],
            settings=_settings(app_token=""),
        )
        for index in range(5):
            with self.assertLogs("ai_assistant.adapters.slack", level="WARNING") as logs:
                self.assertFalse(client.alert(_alert()))
            output = "\n".join(logs.output)
            self.assertNotIn(BOT_TOKEN, output)
            self.assertNotIn(SIGNING_SECRET, output)
            if index == 2:
                self.assertIn("response exceeded 65536 bytes", output)

        self.assertIsNone(SlackClient._positive_seconds(True))
        self.assertIsNone(SlackClient._positive_seconds("nan"))
        self.assertIsNone(SlackClient._positive_seconds(0))
        self.assertIsNone(SlackClient._positive_seconds(-2))
        self.assertEqual(SlackClient._positive_seconds("2.5"), 2.5)
        self.assertIsNone(SlackClient._retry_after_seconds(_http_error(404, "not found")))

    def test_failed_updates_and_non_blocking_cooldown_short_circuit(self) -> None:
        client, calls, sleeps, now = self._make_client([
            _Response(b'{"ok": true, "ts": "200.1"}'),
            _Response(b'{"ok": false, "error": "cant_update"}'),
            _Response(b'{"ok": false, "error": "cant_update"}'),
        ])
        now[0] = 1.0
        self.assertTrue(client.notify(_notification(task_id=f"slack:{CHANNEL_ID}")))
        with self.assertLogs("ai_assistant.adapters.slack", level="WARNING"):
            self.assertFalse(client.notify(_notification(
                task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.RUNNING, progress=50,
            )))
        # Non-terminal failure keeps the tracked message.
        self.assertIn((f"slack:{CHANNEL_ID}", CHANNEL_ID), client._tracked)
        with self.assertLogs("ai_assistant.adapters.slack", level="WARNING"):
            self.assertFalse(client.notify(_notification(
                task_id=f"slack:{CHANNEL_ID}", status=NotificationStatus.COMPLETED, progress=100, summary="No",
            )))
        # Terminal failure still releases the tracker without recording summary.
        self.assertNotIn((f"slack:{CHANNEL_ID}", CHANNEL_ID), client._tracked)
        self.assertNotIn(CHANNEL_ID, client._delivered_slack_summary)

        # Direct non-blocking edit returns None during active cooldown without sleeping.
        client._defer_for_rate_limit(10.0)
        count_before = len(calls)
        self.assertFalse(client._edit_text("200.1", "x", CHANNEL_ID, wait_for_rate_limit=False))
        self.assertEqual(len(calls), count_before)
        self.assertEqual(sleeps, [])

    def test_throttled_stream_when_tracker_vanished_is_noop(self) -> None:
        client, _calls, _, now = self._make_client([_Response(b'{"ok": true, "ts": "120.1"}')])
        now[0] = 1.0
        self.assertTrue(client.notify(_notification(task_id="vanish")))

        def remove_and_return_soon() -> float:
            client._tracked.pop(("vanish", CHANNEL_ID), None)
            return 2.0

        client._clock = remove_and_return_soon
        self.assertTrue(client.stream("vanish", "x"))

    def test_routes_slack_originated_tasks_to_sender_and_broadcasts_others(self) -> None:
        dm_id = "D0TESTDM999"
        dual = SlackSettings(
            enabled=True,
            bot_token=BOT_TOKEN,
            app_token=APP_TOKEN,
            signing_secret=SIGNING_SECRET,
            channel_id=CHANNEL_ID,
            dm_channel_id=dm_id,
            timeout_seconds=10,
        )
        self.assertEqual(dual.channel_ids, (CHANNEL_ID, dm_id))
        env_settings = SlackSettings.from_env({
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_CHANNEL_ID": CHANNEL_ID,
            "SLACK_DM_CHANNEL_ID": dm_id,
        })
        self.assertEqual(env_settings.channel_ids, (CHANNEL_ID, dm_id))
        # Deduplicate when both env vars hold the same id.
        same = SlackSettings.from_env({
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_CHANNEL_ID": CHANNEL_ID,
            "SLACK_DM_CHANNEL_ID": CHANNEL_ID,
        })
        self.assertEqual(same.channel_ids, (CHANNEL_ID,))
        # DM-only configuration is still considered configured.
        dm_only = SlackSettings.from_env({
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_DM_CHANNEL_ID": dm_id,
        })
        self.assertTrue(dm_only.configured)
        self.assertEqual(dm_only.channel_ids, (dm_id,))

        client, calls, _, now = self._make_client(
            [
                _Response(b'{"ok": true, "ts": "1.1"}'),
                _Response(b'{"ok": true, "ts": "2.1"}'),
                _Response(b'{"ok": true, "ts": "3.1"}'),
                _Response(b'{"ok": true, "ts": "3.2"}'),
                _Response(b'{"ok": true, "ts": "3.1"}'),
                _Response(b'{"ok": true, "ts": "3.2"}'),
                _Response(b'{"ok": true, "ts": "4.1"}'),
                _Response(b'{"ok": true, "ts": "4.2"}'),
                _Response(b'{"ok": true, "ts": "5.1"}'),
                _Response(b'{"ok": true, "ts": "5.2"}'),
            ],
            settings=dual,
        )
        now[0] = 1.0
        # Prompt from channel notifies only channel.
        self.assertTrue(client.notify(_notification(task_id=f"slack:{CHANNEL_ID}")))
        self.assertEqual([c[1]["channel"] for c in calls], [CHANNEL_ID])
        # Prompt from DM notifies only DM.
        self.assertTrue(client.notify(_notification(task_id=f"slack:{dm_id}")))
        self.assertEqual([c[1]["channel"] for c in calls], [CHANNEL_ID, dm_id])
        # Non-Slack task broadcasts notify, stream and alert to BOTH channel and DM.
        calls.clear()
        self.assertTrue(client.notify(_notification(task_id="desktop-task")))
        self.assertEqual([c[1]["channel"] for c in calls], [CHANNEL_ID, dm_id])
        now[0] = 5.0
        self.assertTrue(client.stream("desktop-task", "progress"))
        self.assertEqual(
            [(c[0], c[1]["channel"], c[1]["ts"]) for c in calls[2:]],
            [
                (f"{SLACK_API_BASE}/chat.update", CHANNEL_ID, "3.1"),
                (f"{SLACK_API_BASE}/chat.update", dm_id, "3.2"),
            ],
        )
        self.assertTrue(client.alert(_alert(task_id="desktop-task")))
        self.assertEqual([c[1]["channel"] for c in calls[4:]], [CHANNEL_ID, dm_id])
        # Unknown slack:<id> outside configured list also broadcasts to both.
        self.assertTrue(client.alert(_alert(task_id="slack:CUNKNOWN")))
        self.assertEqual([c[1]["channel"] for c in calls[6:]], [CHANNEL_ID, dm_id])


class CompositeAndBootstrapNotifierTests(unittest.TestCase):
    def test_composite_notifier_fans_out_and_contains_failures(self) -> None:
        empty = CompositeNotifier(())
        self.assertEqual(empty.ports, ())
        self.assertFalse(empty.notify(_notification()))
        self.assertFalse(empty.alert(_alert()))
        self.assertFalse(empty.stream("t1", "d"))

        failing = _RecordingPort(fail=True)
        false_port = _RecordingPort(result=False)
        ok_port = _RecordingPort(result=True)
        composite = CompositeNotifier((failing, false_port, ok_port))
        self.assertEqual(len(composite.ports), 3)

        with self.assertLogs("ai_assistant.agents.notifications", level="WARNING"):
            self.assertFalse(composite.notify(_notification()))
        with self.assertLogs("ai_assistant.agents.notifications", level="WARNING"):
            self.assertFalse(composite.alert(_alert()))
        with self.assertLogs("ai_assistant.agents.notifications", level="WARNING"):
            self.assertFalse(composite.stream("t1", "delta"))

        for port in (failing, false_port, ok_port):
            self.assertEqual([kind for kind, _ in port.events], ["notify", "alert", "stream"])

        both_ok = CompositeNotifier((_RecordingPort(True), _RecordingPort(True)))
        self.assertTrue(both_ok.notify(_notification()))
        self.assertTrue(both_ok.alert(_alert()))
        self.assertTrue(both_ok.stream("t1", "delta"))

    def test_bootstrap_slack_and_combine_helpers(self) -> None:
        self.assertIsNone(_create_slack_notifier(_settings(enabled=False)))
        self.assertIsNone(_create_slack_notifier(_settings(channel_id="")))
        slack = _create_slack_notifier(_settings())
        self.assertIsInstance(slack, SlackClient)

        self.assertIsNone(_combine_notifiers(None, None))
        self.assertIs(_combine_notifiers(None, slack), slack)
        other = _RecordingPort()
        combined = _combine_notifiers(slack, other)
        self.assertIsInstance(combined, CompositeNotifier)
        self.assertEqual(combined.ports, (slack, other))


if __name__ == "__main__":
    unittest.main()

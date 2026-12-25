"""Inbound Telegram chat contracts (ADR 0066).

Covers the pure reply-splitting contract, the ``getUpdates`` long-poll adapter
(offset progression, chat allowlist, bounded response, token redaction), the
background polling worker lifecycle/containment and the agent-backed handler
wired by the composition root.
"""
from __future__ import annotations

import json
import threading
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs

from ai_assistant.adapters.telegram import (
    _GET_UPDATES_REQUEST_TIMEOUT_SECONDS,
    _HANDLER_ERROR_REPLY,
    _MAX_INBOUND_RESPONSE_BYTES,
    TELEGRAM_API_BASE,
    TelegramClient,
    TelegramPollingWorker,
    TelegramUpdatePoller,
)
from ai_assistant.agents.models import AgentExecuteRequest
from ai_assistant.agents.service import latest_final_answer
from ai_assistant.agents.telegram_chat import (
    EMPTY_REPLY,
    TelegramChatHandler,
    telegram_session_id,
)
from ai_assistant.bootstrap.server import _create_telegram_polling_worker
from ai_assistant.domain.memory import DEFAULT_MEMORY_OWNER
from ai_assistant.domain.telegram import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    TelegramMessage,
    split_telegram_message,
)
from ai_assistant.settings import TelegramSettings

TOKEN = "123456789:TEST-TOKEN"
CHAT_ID = "4242"


def _settings(**overrides: object) -> TelegramSettings:
    values: dict[str, object] = {
        "enabled": True,
        "bot_token": TOKEN,
        "chat_id": CHAT_ID,
        "timeout_seconds": 7,
    }
    values.update(overrides)
    return TelegramSettings(**values)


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


class _TextSplitterTests(unittest.TestCase):
    def test_empty_and_short_texts_are_not_split(self) -> None:
        self.assertEqual(split_telegram_message(""), [])
        self.assertEqual(split_telegram_message("short", limit=10), ["short"])
        self.assertEqual(split_telegram_message("abcd", limit=4), ["abcd"])

    def test_positive_limit_is_required(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                split_telegram_message("text", limit=limit)

    def test_newline_then_space_then_hard_cut_preserve_every_character(self) -> None:
        cases = [
            ("abc\ndefg", 5, ["abc", "\ndefg"]),
            ("abc defg", 5, ["abc", " defg"]),
            ("abcdefg", 4, ["abcd", "efg"]),
            ("\nabcdef", 3, ["\nab", "cde", "f"]),
            ("\nab cdX", 5, ["\nab", " cdX"]),
            ("abc def\nghi", 8, ["abc def", "\nghi"]),
            ("abc\ndef\nghi", 7, ["abc", "\ndef", "\nghi"]),
        ]
        for text, limit, expected in cases:
            with self.subTest(text=text, limit=limit):
                chunks = split_telegram_message(text, limit=limit)
                self.assertEqual(chunks, expected)
                self.assertTrue(all(len(chunk) <= limit for chunk in chunks))
                self.assertEqual("".join(chunks), text)

    def test_telegram_default_limit_matches_telegram_bot_api(self) -> None:
        self.assertEqual(TELEGRAM_MAX_MESSAGE_LENGTH, 4096)


class _ClientReplyTests(unittest.TestCase):
    def test_send_message_splits_long_replies_across_requests(self) -> None:
        requests: list[object] = []

        def opener(request: object, *, timeout: int) -> _Response:
            requests.append(request)
            return _Response(b'{"ok": true}')

        text = ("a" * TELEGRAM_MAX_MESSAGE_LENGTH) + "\n" + ("b" * 100)
        client = TelegramClient(_settings(), opener)
        self.assertTrue(client.send_message(text))
        self.assertEqual(len(requests), 2)
        sent: list[str] = []
        for request in requests:
            body = parse_qs(request.data.decode("utf-8"))  # type: ignore[attr-defined]
            self.assertEqual(body["chat_id"], [CHAT_ID])
            self.assertLessEqual(len(body["text"][0]), TELEGRAM_MAX_MESSAGE_LENGTH)
            sent.append(body["text"][0])
        self.assertEqual("".join(sent), text)

    def test_send_message_stops_on_first_rejected_chunk(self) -> None:
        requests: list[object] = []

        def opener(request: object, *, timeout: int) -> _Response:
            requests.append(request)
            return _Response(b'{"ok": false}')

        client = TelegramClient(_settings(), opener)
        text = ("a" * TELEGRAM_MAX_MESSAGE_LENGTH) + ("b" * 10)
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertFalse(client.send_message(text))
        self.assertEqual(len(requests), 1)
        self.assertIn("ok=False", "\n".join(logs.output))

    def test_send_message_of_empty_text_is_a_noop(self) -> None:
        called = False

        def opener(*_args: object, **_kwargs: object) -> _Response:
            nonlocal called
            called = True
            return _Response(b'{"ok": true}')

        self.assertTrue(TelegramClient(_settings(), opener).send_message(""))
        self.assertFalse(called)


class _PollerTests(unittest.TestCase):
    def test_poll_posts_get_updates_filters_chat_and_advances_offset(self) -> None:
        calls: list[tuple[object, int]] = []
        responses = [
            _Response(json.dumps({
                "ok": True,
                "result": [
                    "not-an-update",
                    {"update_id": 10, "message": {
                        "chat": {"id": 4242}, "text": "  Xin chào  ",
                    }},
                    {"update_id": 9, "message": {
                        "chat": {"id": 4242}, "text": "older",
                    }},
                    {"update_id": True, "message": {
                        "chat": {"id": 4242}, "text": "bool id",
                    }},
                    {"message": {"chat": {"id": 4242}, "text": "missing id"}},
                    {"update_id": 11, "edited_message": {"text": "ignored"}},
                    {"update_id": 12, "message": "not-a-message"},
                    {"update_id": 13, "message": {
                        "chat": "not-a-chat", "text": "ignored",
                    }},
                    {"update_id": 14, "message": {
                        "chat": {"id": True}, "text": "ignored",
                    }},
                    {"update_id": 15, "message": {
                        "chat": {"id": "4242"}, "text": "ignored",
                    }},
                    {"update_id": 16, "message": {
                        "chat": {"id": 9999}, "text": "other chat",
                    }},
                    {"update_id": 17, "message": {
                        "chat": {"id": 4242}, "text": 123,
                    }},
                    {"update_id": 18, "message": {
                        "chat": {"id": 4242}, "text": "   ",
                    }},
                    {"update_id": 19, "message": {
                        "chat": {"id": 4242},
                    }},
                ],
            }).encode("utf-8")),
            _Response(b'{"ok": true, "result": []}'),
        ]

        def opener(request: object, *, timeout: int) -> _Response:
            calls.append((request, timeout))
            return responses.pop(0)

        poller = TelegramUpdatePoller(_settings(), opener)
        first = poller.poll()
        self.assertEqual(
            [(message.update_id, message.chat_id, message.text) for message in first],
            [(10, CHAT_ID, "Xin chào"), (9, CHAT_ID, "older")],
        )
        self.assertEqual(poller.poll(), [])

        self.assertEqual(len(calls), 2)
        first_request, first_timeout = calls[0]
        self.assertEqual(first_timeout, _GET_UPDATES_REQUEST_TIMEOUT_SECONDS)
        self.assertEqual(first_request.get_method(), "POST")
        self.assertEqual(
            first_request.full_url,
            f"{TELEGRAM_API_BASE}/bot{TOKEN}/getUpdates",
        )
        self.assertEqual(
            first_request.get_header("Content-type"),
            "application/x-www-form-urlencoded",
        )
        self.assertEqual(
            first_request.get_header("User-agent"),
            "3D-Reconstruction-AIAssistant/3.0",
        )
        first_body = parse_qs(first_request.data.decode("utf-8"))
        self.assertEqual(first_body["timeout"], ["2"])
        self.assertEqual(first_body["allowed_updates"], ['["message"]'])
        self.assertNotIn("offset", first_body)
        second_body = parse_qs(calls[1][0].data.decode("utf-8"))
        self.assertEqual(second_body["offset"], ["20"])

    def test_boolean_chat_ids_never_match_the_configured_chat_id(self) -> None:
        poller = TelegramUpdatePoller(
            _settings(chat_id="True"),
            lambda *_args, **_kwargs: _Response(json.dumps({
                "ok": True,
                "result": [
                    {"update_id": 1, "message": {
                        "chat": {"id": True}, "text": "not a real chat",
                    }},
                    {"update_id": 2, "message": {
                        "chat": {"id": False}, "text": "not a real chat",
                    }},
                ],
            }).encode("utf-8")),
        )
        self.assertEqual(poller.poll(), [])
        second = []

        def opener(request: object, *, timeout: int) -> _Response:
            second.append(parse_qs(request.data.decode("utf-8")))  # type: ignore[attr-defined]
            return _Response(b'{"ok": true, "result": []}')

        poller._open = opener
        poller.poll()
        self.assertEqual(second[0]["offset"], ["3"])

    def test_unconfigured_poller_skips_network_and_logs(self) -> None:
        called = False

        def opener(*_args: object, **_kwargs: object) -> _Response:
            nonlocal called
            called = True
            return _Response(b'{"ok": true, "result": []}')

        with self.assertLogs("ai_assistant.adapters.telegram", level="INFO") as logs:
            poller = TelegramUpdatePoller(_settings(enabled=False), opener)
            self.assertEqual(poller.poll(), [])
        self.assertFalse(called)
        self.assertIn("not configured", "\n".join(logs.output))

    def test_default_opener_is_bound_and_callable(self) -> None:
        poller = TelegramUpdatePoller(_settings())
        self.assertTrue(callable(poller._open))

    def test_poll_contains_request_and_payload_failures_with_redaction(self) -> None:
        def failing(*_args: object, **_kwargs: object) -> _Response:
            raise RuntimeError(f"request to {TOKEN} failed")  # noqa: TRY003 - test probe

        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            poller = TelegramUpdatePoller(_settings(), failing)
            self.assertEqual(poller.poll(), [])
        output = "\n".join(logs.output)
        self.assertIn("Telegram polling failed", output)
        self.assertIn("***", output)
        self.assertNotIn(TOKEN, output)

        oversized = TelegramUpdatePoller(
            _settings(),
            lambda *_args, **_kwargs: _Response(
                b"x" * (_MAX_INBOUND_RESPONSE_BYTES + 1),
            ),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertEqual(oversized.poll(), [])
        self.assertIn(
            f"exceeded {_MAX_INBOUND_RESPONSE_BYTES} bytes",
            "\n".join(logs.output),
        )

        invalid = TelegramUpdatePoller(
            _settings(),
            lambda *_args, **_kwargs: _Response(b"not-json"),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertEqual(invalid.poll(), [])
        self.assertIn("invalid JSON", "\n".join(logs.output))

        rejected_cases = [
            (b'{"ok": false}', "ok=False"),
            (b'{"ok": 1, "result": []}', "ok=1"),
            (b"[]", "ok=non-object"),
            (b'{"ok": true, "result": {}}', "non-list result"),
            (b'{"ok": true, "result": "bad"}', "non-list result"),
        ]
        for payload, expected in rejected_cases:
            with self.subTest(payload=payload):
                poller = TelegramUpdatePoller(
                    _settings(),
                    lambda *_args, _payload=payload, **_kwargs: _Response(_payload),
                )
                with self.assertLogs(
                    "ai_assistant.adapters.telegram", level="WARNING",
                ) as logs:
                    self.assertEqual(poller.poll(), [])
                self.assertIn(expected, "\n".join(logs.output))


class _HandlerTests(unittest.TestCase):
    def test_handler_routes_through_agent_service_on_a_stable_chat_session(self) -> None:
        service = MagicMock()
        service.execute.return_value = {
            "steps": [
                {"type": "final_answer", "content": "first"},
                {"type": "final_answer", "content": "second"},
            ],
        }
        handler = TelegramChatHandler(service)
        result = handler.handle(CHAT_ID, "Tỉ giá hối đoái USD so VND hôm nay?")
        self.assertEqual(result, "second")
        request = service.execute.call_args.args[0]
        self.assertIsInstance(request, AgentExecuteRequest)
        self.assertEqual(request.task, "Tỉ giá hối đoái USD so VND hôm nay?")
        self.assertEqual(request.session_id, f"telegram:{CHAT_ID}")
        self.assertEqual(request.language, "vi")
        self.assertEqual(
            service.execute.call_args.kwargs,
            {"owner": DEFAULT_MEMORY_OWNER, "client_host": "telegram"},
        )

    def test_handler_replies_with_empty_marker_when_there_is_no_answer(self) -> None:
        for result in ({"steps": []}, {}, {"steps": [
            {"type": "pending_approval", "content": "waiting"},
        ]}):
            with self.subTest(result=result):
                service = MagicMock()
                service.execute.return_value = result
                self.assertEqual(
                    TelegramChatHandler(service).handle(CHAT_ID, "hi"),
                    EMPTY_REPLY,
                )

    def test_session_id_is_bounded(self) -> None:
        self.assertEqual(telegram_session_id(CHAT_ID), f"telegram:{CHAT_ID}")
        long_id = telegram_session_id("1" * 200)
        self.assertEqual(len(long_id), 128)
        self.assertTrue(long_id.startswith("telegram:"))

    def test_latest_final_answer_skips_malformed_steps(self) -> None:
        self.assertEqual(latest_final_answer(None), "")
        self.assertEqual(latest_final_answer("not-a-list"), "")
        steps = [
            "not-a-step",
            {"type": "tool_result", "content": "tool output"},
            {"type": "final_answer", "content": 42},
            {"type": "final_answer", "content": "   "},
            {"type": "final_answer", "content": "first"},
            {"type": "final_answer", "content": "second"},
        ]
        self.assertEqual(latest_final_answer(steps), "second")


class _WorkerTests(unittest.TestCase):
    def test_worker_processes_batches_and_stops_cleanly(self) -> None:
        sent_event = threading.Event()
        sent: list[str] = []
        handled: list[tuple[str, str]] = []

        class _Poller:
            def __init__(self) -> None:
                self.calls = 0

            def poll(self) -> list[TelegramMessage]:
                self.calls += 1
                if self.calls == 1:
                    return [TelegramMessage(1, CHAT_ID, "hello")]
                return []

        class _Handler:
            def handle(self, chat_id: str, text: str) -> str:
                handled.append((chat_id, text))
                return f"reply:{text}"

        def send(reply: str) -> bool:
            sent.append(reply)
            sent_event.set()
            return True

        worker = TelegramPollingWorker(
            _Poller(), send, _Handler(), poll_interval=0.001,
        )
        self.addCleanup(worker.close, timeout_seconds=0.2)
        self.assertTrue(worker.start())
        self.assertFalse(worker.start())
        self.assertTrue(sent_event.wait(timeout=2))
        self.assertTrue(worker.close(timeout_seconds=2))
        self.assertEqual(handled, [(CHAT_ID, "hello")])
        self.assertEqual(sent, ["reply:hello"])
        self.assertFalse(worker.start())
        self.assertIsNotNone(worker._thread)
        self.assertFalse(worker._thread.is_alive())

    def test_worker_run_waits_on_empty_polls_and_stops_between_messages(self) -> None:
        sent: list[str] = []
        handled: list[str] = []
        calls = 0
        worker: TelegramPollingWorker

        class _Poller:
            def poll(self) -> list[TelegramMessage]:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return []
                if calls == 2:
                    return [TelegramMessage(1, CHAT_ID, "first")]
                worker._stop.set()
                return [TelegramMessage(2, CHAT_ID, "second")]

        class _Handler:
            def handle(self, chat_id: str, text: str) -> str:
                handled.append(text)
                return f"reply:{text}"

        worker = TelegramPollingWorker(
            _Poller(), lambda reply: sent.append(reply) or True, _Handler(),
            poll_interval=0.0,
        )
        worker._run()
        self.assertEqual(calls, 3)
        self.assertEqual(handled, ["first"])
        self.assertEqual(sent, ["reply:first"])

    def test_worker_start_failure_leaves_it_retryable(self) -> None:
        worker = TelegramPollingWorker(MagicMock(), lambda _reply: True, MagicMock())
        failed = MagicMock()
        failed.start.side_effect = RuntimeError("start boom")
        started = MagicMock()
        started.is_alive.return_value = False
        with patch(
            "ai_assistant.adapters.telegram.threading.Thread",
            side_effect=[failed, started],
        ):
            with self.assertRaisesRegex(RuntimeError, "start boom"):
                worker.start()
            self.assertIsNone(worker._thread)
            self.assertTrue(worker.start())
            self.assertIs(worker._thread, started)

    def test_dispatch_contains_handler_and_reply_failures(self) -> None:
        sent: list[str] = []

        class _FailingHandler:
            def handle(self, chat_id: str, text: str) -> str:
                raise RuntimeError("handler secret detail")  # noqa: TRY003 - test probe

        worker = TelegramPollingWorker(
            MagicMock(), sent.append, _FailingHandler(),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            worker._dispatch(TelegramMessage(1, CHAT_ID, "hi"))
        output = "\n".join(logs.output)
        self.assertIn("Telegram inbound handler failed: RuntimeError", output)
        self.assertNotIn("handler secret detail", output)
        self.assertEqual(sent, [_HANDLER_ERROR_REPLY])

        class _BlankHandler:
            def handle(self, chat_id: str, text: str) -> str:
                return "   "

        sent.clear()
        TelegramPollingWorker(MagicMock(), sent.append, _BlankHandler())._dispatch(
            TelegramMessage(2, CHAT_ID, "hi"),
        )
        self.assertEqual(sent, [])

        class _OkHandler:
            def handle(self, chat_id: str, text: str) -> str:
                return "answer"

        def failing_send(_reply: str) -> bool:
            raise RuntimeError("send secret detail")  # noqa: TRY003 - test probe

        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            TelegramPollingWorker(MagicMock(), failing_send, _OkHandler())._dispatch(
                TelegramMessage(3, CHAT_ID, "hi"),
            )
        output = "\n".join(logs.output)
        self.assertIn("Telegram inbound reply failed: RuntimeError", output)
        self.assertNotIn("send secret detail", output)

    def test_poll_safely_contains_poll_exceptions(self) -> None:
        class _BrokenPoller:
            def poll(self) -> list[TelegramMessage]:
                raise RuntimeError("poll secret detail")  # noqa: TRY003 - test probe

        worker = TelegramPollingWorker(
            _BrokenPoller(), lambda _reply: True, MagicMock(),
        )
        with self.assertLogs("ai_assistant.adapters.telegram", level="WARNING") as logs:
            self.assertEqual(worker._poll_safely(), [])
        output = "\n".join(logs.output)
        self.assertIn("Telegram inbound polling failed: RuntimeError", output)
        self.assertNotIn("poll secret detail", output)

    def test_close_handles_unstarted_and_still_running_workers(self) -> None:
        unstarted = TelegramPollingWorker(MagicMock(), lambda _reply: True, MagicMock())
        self.assertTrue(unstarted.close())
        self.assertTrue(unstarted._stop.is_set())
        self.assertFalse(unstarted.start())

        stuck = TelegramPollingWorker(MagicMock(), lambda _reply: True, MagicMock())
        thread = MagicMock()
        thread.is_alive.return_value = True
        stuck._thread = thread
        self.assertFalse(stuck.close(timeout_seconds=0.25))
        thread.join.assert_called_once_with(0.25)


class _CompositionHelperTests(unittest.TestCase):
    def test_builder_gates_on_configuration_and_wires_all_three_parts(self) -> None:
        disabled = TelegramSettings(False, TOKEN, CHAT_ID, 7)
        self.assertIsNone(_create_telegram_polling_worker(disabled, MagicMock(), MagicMock()))

        settings = _settings()
        self.assertIsNone(_create_telegram_polling_worker(settings, None, MagicMock()))

        client = TelegramClient(settings, lambda *_args, **_kwargs: _Response(b'{"ok": true}'))
        service = MagicMock()
        worker = _create_telegram_polling_worker(settings, client, service)
        self.assertIsInstance(worker, TelegramPollingWorker)
        self.assertIsInstance(worker._poller, TelegramUpdatePoller)
        self.assertIsInstance(worker._handler, TelegramChatHandler)
        self.assertIs(worker._handler._service, service)
        self.assertEqual(worker._poller._settings, settings)
        self.assertEqual(worker._send, client.send_message)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Slack Socket Mode two-way chat (ADR 0068)."""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import unittest
from typing import Any
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from ai_assistant.adapters.http_policy import NoRedirect
from ai_assistant.adapters.slack_socket import (
    _HANDLER_ERROR_REPLY,
    _WS_GUID,
    SlackSocketWorker,
    StdlibWebSocket,
    _encode_client_frame,
    _SocketStream,
    _validate_handshake,
    open_socket_mode_url,
)
from ai_assistant.agents.slack_chat import EMPTY_REPLY, SlackChatHandler, slack_session_id
from ai_assistant.bootstrap.server import _create_slack_socket_worker
from ai_assistant.domain.slack import (
    SLACK_MAX_MESSAGE_LENGTH,
    SlackMessage,
    parse_slack_envelope,
    split_slack_message,
)
from ai_assistant.settings import SlackSettings

APP_TOKEN = "xapp-secret-token"
CHANNEL_ID = "C0TESTCHAN"


def _settings(**overrides: Any) -> SlackSettings:
    values: dict[str, Any] = {
        "enabled": True,
        "bot_token": "xoxb-secret-token",
        "app_token": APP_TOKEN,
        "signing_secret": "signing-secret",
        "channel_id": CHANNEL_ID,
        "timeout_seconds": 5,
    }
    values.update(overrides)
    return SlackSettings(**values)


def _response(body: bytes) -> Any:
    class _Resp:
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            return body if size < 0 else body[:size]

    return _Resp()


def _server_frame(opcode: int, payload: bytes, *, masked: bool = False) -> bytes:
    header = bytearray([0x80 | opcode])
    length = len(payload)
    mask_bit = 0x80 if masked else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65_536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if masked:
        return bytes(header) + b"\x00\x00\x00\x00" + payload
    return bytes(header) + payload


class _FakeSocket:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.sent = bytearray()
        self.closed = False
        self.timeout: float | None = None

    def recv(self, _size: int) -> bytes:
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def sendall(self, data: bytes) -> None:
        self.sent.extend(data)

    def settimeout(self, value: float | None) -> None:
        self.timeout = value

    def close(self) -> None:
        self.closed = True


class _FakeWS:
    def __init__(self, frames: list[str | BaseException | None]) -> None:
        self._frames = list(frames)
        self.sent: list[str] = []
        self.closed = False

    def recv_text(self) -> str | None:
        if not self._frames:
            return None
        item = self._frames.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def send_text(self, text: str) -> None:
        self.sent.append(text)

    def close(self) -> None:
        self.closed = True


class SlackDomainInboundTests(unittest.TestCase):
    def test_split_slack_message_and_session_id(self) -> None:
        self.assertEqual(SLACK_MAX_MESSAGE_LENGTH, 4000)
        self.assertEqual(slack_session_id("C123"), "slack:C123")
        self.assertEqual(len(slack_session_id("C" * 200)), 128)
        with self.assertRaises(ValueError):
            split_slack_message("x", limit=0)
        self.assertEqual(split_slack_message(""), [])
        self.assertEqual(split_slack_message("a\nb\nc", limit=3), ["a", "\nb", "\nc"])
        self.assertEqual(split_slack_message("aa bb", limit=4), ["aa", " bb"])
        self.assertEqual(split_slack_message("abcdef", limit=2), ["ab", "cd", "ef"])

    def test_parse_slack_envelope_filters_and_accepts_human_messages(self) -> None:
        self.assertEqual(parse_slack_envelope("not-dict", allowed_channel_id=CHANNEL_ID), (None, "", None))
        self.assertEqual(
            parse_slack_envelope({"envelope_id": "e0", "type": "hello"}, allowed_channel_id=CHANNEL_ID),
            ("e0", "hello", None),
        )
        self.assertEqual(
            parse_slack_envelope({"envelope_id": "e1", "type": "events_api", "payload": []}, allowed_channel_id=CHANNEL_ID),
            ("e1", "events_api", None),
        )
        self.assertEqual(
            parse_slack_envelope({"envelope_id": "e2", "type": "events_api", "payload": {"event": []}}, allowed_channel_id=CHANNEL_ID),
            ("e2", "events_api", None),
        )
        # Wrong type / channel / bot_id / subtype / bot user / empty text
        for event in (
            {"type": "reaction_added", "channel": CHANNEL_ID, "text": "hi"},
            {"type": "message", "channel": "COTHER", "text": "hi"},
            {"type": "message", "channel": CHANNEL_ID, "bot_id": "B1", "text": "hi"},
            {"type": "message", "channel": CHANNEL_ID, "subtype": "message_changed", "text": "hi"},
            {"type": "message", "channel": CHANNEL_ID, "user": "UBOT", "text": "hi"},
            {"type": "message", "channel": CHANNEL_ID, "text": 123},
            {"type": "message", "channel": CHANNEL_ID, "text": "   "},
            {"type": "app_mention", "channel": CHANNEL_ID, "text": "<@UBOT>   "},
        ):
            env_id, env_type, msg = parse_slack_envelope(
                {"envelope_id": "e-skip", "type": "events_api", "payload": {"event": event}},
                allowed_channel_id=CHANNEL_ID,
                bot_user_id="UBOT",
            )
            self.assertEqual((env_id, env_type, msg), ("e-skip", "events_api", None))

        # Valid plain message
        env_id, env_type, msg = parse_slack_envelope(
            {
                "envelope_id": "e-ok",
                "type": "events_api",
                "payload": {
                    "event_id": "Ev1",
                    "event": {"type": "message", "channel": CHANNEL_ID, "user": "U1", "text": " xin chào ", "ts": "1.2"},
                },
            },
            allowed_channel_id=CHANNEL_ID,
            bot_user_id="UBOT",
        )
        self.assertEqual(env_id, "e-ok")
        self.assertEqual(env_type, "events_api")
        self.assertEqual(msg, SlackMessage(event_id="Ev1", channel_id=CHANNEL_ID, text="xin chào", ts="1.2"))

        # Valid app_mention strips leading mention and falls back to envelope_id
        _, _, mention = parse_slack_envelope(
            {
                "envelope_id": "e-mention",
                "type": "events_api",
                "payload": {
                    "event": {"type": "app_mention", "channel": CHANNEL_ID, "text": "<@UBOT> giúp tôi"},
                },
            },
            allowed_channel_id=CHANNEL_ID,
        )
        self.assertEqual(mention, SlackMessage(event_id="e-mention", channel_id=CHANNEL_ID, text="giúp tôi", ts=""))


class SlackChatHandlerTests(unittest.TestCase):
    def test_routes_message_through_agent_service(self) -> None:
        service = MagicMock()
        service.execute.return_value = {"steps": [{"type": "final_answer", "content": "Đã xong"}]}
        handler = SlackChatHandler(service)
        self.assertEqual(handler.handle(CHANNEL_ID, "Chào agent"), "Đã xong")
        req = service.execute.call_args.args[0]
        self.assertEqual(req.task, "Chào agent")
        self.assertEqual(req.session_id, f"slack:{CHANNEL_ID}")
        self.assertEqual(service.execute.call_args.kwargs["client_host"], "slack")

        service.execute.return_value = {"steps": []}
        self.assertEqual(handler.handle(CHANNEL_ID, "Trống"), EMPTY_REPLY)


class StdlibWebSocketTests(unittest.TestCase):
    def test_frame_encoding_and_handshake_validation(self) -> None:
        self.assertIsNone(NoRedirect().redirect_request(object(), None, 302, "Found", {}, "https://evil"))
        self.assertEqual(len(_encode_client_frame(0x1, b"hi")), 2 + 4 + 2)
        self.assertEqual(len(_encode_client_frame(0x1, b"a" * 200)), 4 + 4 + 200)
        self.assertEqual(len(_encode_client_frame(0x1, b"a" * 70_000)), 10 + 4 + 70_000)

        key = base64.b64encode(b"0123456789abcdef").decode("ascii")
        accept = base64.b64encode(
            hashlib.sha1((key + _WS_GUID).encode("ascii"), usedforsecurity=False).digest(),
        ).decode("ascii")
        _validate_handshake(
            f"HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: {accept}\r\n\r\n".encode("latin-1"),
            key,
        )
        with self.assertRaises(ValueError):
            _validate_handshake(b"HTTP/1.1 403 Forbidden\r\n\r\n", key)
        with self.assertRaises(ValueError):
            _validate_handshake(b"HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: bad\r\n\r\n", key)

    def test_socket_stream_boundaries_and_close_containment(self) -> None:
        with self.assertRaises(ConnectionError):
            _SocketStream(_FakeSocket([])).read_exact(2)
        with self.assertRaises(ValueError):
            _SocketStream(_FakeSocket([b"x" * 16_384])).read_headers()
        with self.assertRaises(ConnectionError):
            _SocketStream(_FakeSocket([b"HTTP/1.1 101"])).read_headers()

        broken = MagicMock()
        broken.close.side_effect = OSError("close fail")
        _SocketStream(broken).close()

    def test_recv_text_handles_lengths_ping_close_and_errors(self) -> None:
        msg126 = "a" * 200
        sock = _FakeSocket([
            _server_frame(0x9, b"ping"),
            _server_frame(0x1, b"hello"),
            _server_frame(0x1, msg126.encode("utf-8")),
            _server_frame(0x2, b"ignored-binary"),
            _server_frame(0x8, b""),
        ])
        ws = StdlibWebSocket(sock)
        self.assertEqual(ws.recv_text(), "hello")
        self.assertEqual(ws.recv_text(), msg126)
        self.assertIsNone(ws.recv_text())
        self.assertGreater(len(sock.sent), 0)  # pong frame sent

        ws.send_text("ack")
        ws.close()
        self.assertTrue(sock.closed)

        # Masked server frame & oversized frame rejected.
        with self.assertRaises(ValueError):
            StdlibWebSocket(_FakeSocket([_server_frame(0x1, b"hi", masked=True)])).recv_text()
        big_header = bytes([0x81, 127]) + struct.pack("!Q", 512 * 1024 + 1)
        with self.assertRaises(ValueError):
            StdlibWebSocket(_FakeSocket([big_header])).recv_text()

        # Close frame error swallowed.
        bad = MagicMock()
        bad.sendall.side_effect = OSError("broken")
        StdlibWebSocket(bad).close()

    def test_connect_validates_url_and_performs_tls_handshake(self) -> None:
        with self.assertRaises(ValueError):
            StdlibWebSocket.connect("http://slack.com/ws")

        def fake_connect(_addr: tuple[str, int], timeout: float) -> object:
            del timeout
            return object()

        for accept_valid in (True, False):
            captured: list[bytes] = []

            class _TlsSock:
                def settimeout(self, _value: float) -> None:
                    return None

                def sendall(self, data: bytes) -> None:
                    captured.append(data)

                def recv(self, _size: int) -> bytes:
                    raw_req = captured[0].decode("ascii")
                    key_line = next(line for line in raw_req.split("\r\n") if line.startswith("Sec-WebSocket-Key:"))
                    key = key_line.split(":", 1)[1].strip()
                    accept = (
                        base64.b64encode(
                            hashlib.sha1((key + _WS_GUID).encode("ascii"), usedforsecurity=False).digest(),
                        ).decode("ascii")
                        if accept_valid
                        else "wrong"
                    )
                    return f"HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: {accept}\r\n\r\n".encode("latin-1")

                def close(self) -> None:
                    return None

            ctx = MagicMock()
            ctx.wrap_socket.return_value = _TlsSock()
            with patch.object(socket, "create_connection", fake_connect), \
                    patch("ai_assistant.adapters.slack_socket.ssl.create_default_context", return_value=ctx):
                if accept_valid:
                    ws = StdlibWebSocket.connect("wss://wss.slack.com/link?ticket=1")
                    self.assertIsInstance(ws, StdlibWebSocket)
                else:
                    with self.assertRaises(ValueError):
                        StdlibWebSocket.connect("wss://wss.slack.com/link")


class OpenSocketModeUrlTests(unittest.TestCase):
    def test_open_url_gates_errors_and_redacts_token(self) -> None:
        self.assertIsNone(open_socket_mode_url(_settings(app_token="")))
        self.assertEqual(
            open_socket_mode_url(_settings(), lambda *_a, **_k: _response(b'{"ok": true, "url": "wss://wss.slack.com/x"}')),
            "wss://wss.slack.com/x",
        )
        for bad_response in (
            URLError(f"boom {APP_TOKEN}"),
            _response(b'{"ok": true, "pad": "' + b"x" * 65_536 + b'"}'),
            _response(f"not-json {APP_TOKEN}".encode("utf-8")),
            _response(f'{{"ok": false, "error": "invalid_auth {APP_TOKEN}"}}'.encode("utf-8")),
            _response(b'{"ok": true, "url": "https://not-wss"}'),
        ):
            def opener(_req: Any, timeout: int, item: Any = bad_response) -> Any:
                del timeout
                if isinstance(item, BaseException):
                    raise item
                return item

            with self.assertLogs("ai_assistant.adapters.slack_socket", level="WARNING") as logs:
                self.assertIsNone(open_socket_mode_url(_settings(), opener))
            self.assertNotIn(APP_TOKEN, "\n".join(logs.output))


class SlackSocketWorkerTests(unittest.TestCase):
    def test_worker_acks_dedupes_dispatches_and_reconnects_on_disconnect(self) -> None:
        replied: list[str] = []
        done = threading.Event()
        valid_frame = json.dumps({
            "envelope_id": "env-1",
            "type": "events_api",
            "payload": {
                "event_id": "Ev-1",
                "event": {
                    "type": "message",
                    "channel": CHANNEL_ID,
                    "text": "hello",
                    "ts": "1798263071.956869",
                },
            },
        })
        dup_frame = json.dumps({
            "envelope_id": "env-2",
            "type": "events_api",
            "payload": {
                "event_id": "Ev-1",
                "event": {
                    "type": "message",
                    "channel": CHANNEL_ID,
                    "text": "hello",
                    "ts": "1798263071.956869",
                },
            },
        })
        mention_dup_frame = json.dumps({
            "envelope_id": "env-3",
            "type": "events_api",
            "payload": {
                "event_id": "Ev-2",
                "event": {
                    "type": "app_mention",
                    "channel": CHANNEL_ID,
                    "text": "<@U0BOT> hello",
                    "ts": "1798263071.956869",
                },
            },
        })
        no_id_frame = json.dumps({
            "type": "events_api",
            "payload": {"event": {"type": "message", "channel": CHANNEL_ID, "text": "no-id"}},
        })
        ignored_frame = json.dumps({
            "envelope_id": "env-ign",
            "type": "events_api",
            "payload": {"event": {"type": "reaction_added", "channel": CHANNEL_ID}},
        })
        ws = _FakeWS([
            "not-json",
            TimeoutError(),
            ignored_frame,
            valid_frame,
            dup_frame,
            mention_dup_frame,
            no_id_frame,
            json.dumps({"envelope_id": "env-d", "type": "disconnect"}),
        ])
        handler = MagicMock()

        def handle(_channel: str, _text: str) -> str:
            if handler.handle.call_count == 1:
                return "reply-1"
            done.set()
            return ""

        handler.handle.side_effect = handle

        def send(text: str, channel_id: str) -> bool:
            replied.append(f"{channel_id}:{text}")
            return True

        worker = SlackSocketWorker(
            _settings(),
            send,
            handler,
            open_url=lambda _s: "wss://wss.slack.com/ok",
            connect=lambda _url: ws,
            reconnect_interval=0.01,
        )
        self.assertTrue(worker.start())
        self.assertFalse(worker.start())
        self.assertTrue(done.wait(timeout=2.0))
        self.assertTrue(worker.close(timeout_seconds=2.0))
        self.assertEqual(replied, [f"{CHANNEL_ID}:reply-1"])
        self.assertEqual(handler.handle.call_count, 2)
        self.assertIn(json.dumps({"envelope_id": "env-1"}), ws.sent)
        self.assertIn(json.dumps({"envelope_id": "env-2"}), ws.sent)
        self.assertIn(json.dumps({"envelope_id": "env-3"}), ws.sent)
        self.assertIn(json.dumps({"envelope_id": "env-d"}), ws.sent)

    def test_worker_dedupes_event_ids_and_ts_without_blocking_reader(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        acked_second = threading.Event()
        calls: list[str] = []

        first_frame = json.dumps({
            "envelope_id": "env-a",
            "type": "events_api",
            "payload": {
                "event_id": "Ev-A",
                "event": {
                    "type": "message",
                    "channel": CHANNEL_ID,
                    "text": "first",
                    "ts": "100.1",
                },
            },
        })
        second_frame = json.dumps({
            "envelope_id": "env-b",
            "type": "events_api",
            "payload": {
                "event_id": "Ev-B",
                "event": {
                    "type": "app_mention",
                    "channel": CHANNEL_ID,
                    "text": "<@U0BOT> first",
                    "ts": "100.1",
                },
            },
        })
        ws = _FakeWS([
            first_frame,
            second_frame,
            json.dumps({"envelope_id": "env-end", "type": "disconnect"}),
        ])
        orig_send_text = ws.send_text

        def spy_send_text(text: str) -> None:
            orig_send_text(text)
            if text == json.dumps({"envelope_id": "env-b"}):
                acked_second.set()

        ws.send_text = spy_send_text  # type: ignore[method-assign]
        handler = MagicMock()

        def slow_handle(_channel: str, text: str) -> str:
            calls.append(text)
            entered.set()
            release.wait(timeout=2.0)
            return "ok"

        handler.handle.side_effect = slow_handle
        worker = SlackSocketWorker(
            _settings(),
            lambda _r, _ch: True,
            handler,
            open_url=lambda _s: "wss://wss.slack.com/ok",
            connect=lambda _url: ws,
            reconnect_interval=0.05,
        )
        # Exercise _remember_event combinations directly.
        self.assertTrue(worker._remember_event("", ""))
        self.assertTrue(worker._remember_event("Ev-only", ""))
        self.assertFalse(worker._remember_event("Ev-only", ""))
        self.assertTrue(worker._remember_event("", "ts:C1:1"))
        self.assertFalse(worker._remember_event("Ev-other", "ts:C1:1"))
        worker._seen_ids.clear()

        self.assertTrue(worker.start())
        self.assertTrue(entered.wait(timeout=2.0))
        # Reader ACKs the duplicate app_mention even while handler is still blocked.
        self.assertTrue(acked_second.wait(timeout=2.0))
        release.set()
        self.assertTrue(worker.close(timeout_seconds=2.0))
        self.assertEqual(calls, ["first"])

        # _run_dispatch exits without dispatching when _stop is already set.
        stopped = SlackSocketWorker(_settings(), lambda _r, _ch: True, MagicMock())
        stopped._stop.set()
        stopped._queue.put(SlackMessage("e1", CHANNEL_ID, "ignored", "200.1"))
        stopped._run_dispatch()
        stopped._handler.handle.assert_not_called()

    def test_worker_routes_channel_and_dm_replies_to_matching_channel(self) -> None:
        dm_id = "D0TESTDM123"
        routed: list[tuple[str, str]] = []
        settings = SlackSettings(
            enabled=True,
            bot_token="xoxb-test",
            app_token="xapp-test",
            signing_secret="secret",
            channel_id=CHANNEL_ID,
            dm_channel_id=dm_id,
            timeout_seconds=5,
        )
        handler = MagicMock()
        handler.handle.side_effect = lambda ch, text: f"reply-to-{ch}:{text}"
        worker = SlackSocketWorker(
            settings,
            lambda text, ch: routed.append((ch, text)) or True,
            handler,
        )
        worker._dispatch(SlackMessage("e1", CHANNEL_ID, "from-ch", "1.0"))
        worker._dispatch(SlackMessage("e2", dm_id, "from-dm", "2.0"))
        self.assertEqual(routed, [
            (CHANNEL_ID, f"reply-to-{CHANNEL_ID}:from-ch"),
            (dm_id, f"reply-to-{dm_id}:from-dm"),
        ])
        _, _, dm_msg = parse_slack_envelope(
            {
                "envelope_id": "e-dm",
                "type": "events_api",
                "payload": {
                    "event_id": "Ev-DM",
                    "event": {"type": "message", "channel": dm_id, "text": "hi dm", "ts": "9.1"},
                },
            },
            allowed_channel_ids=(CHANNEL_ID, dm_id),
        )
        self.assertEqual(dm_msg, SlackMessage("Ev-DM", dm_id, "hi dm", "9.1"))
        _, _, other_msg = parse_slack_envelope(
            {
                "envelope_id": "e-other",
                "type": "events_api",
                "payload": {
                    "event_id": "Ev-O",
                    "event": {"type": "message", "channel": "COTHER", "text": "nope"},
                },
            },
            allowed_channel_ids=(CHANNEL_ID, dm_id),
        )
        self.assertIsNone(other_msg)

    def test_worker_contains_connect_stream_handler_and_reply_failures(self) -> None:
        replies: list[str] = []
        handler = MagicMock()
        handler.handle.side_effect = RuntimeError("secret handler detail")
        worker = SlackSocketWorker(
            _settings(),
            lambda text, _ch: replies.append(text) or (_ for _ in ()).throw(RuntimeError("reply fail")),
            handler,
            open_url=lambda _s: (_ for _ in ()).throw(RuntimeError("open fail")),
            connect=lambda _u: _FakeWS([]),
            reconnect_interval=0.0,
        )
        with self.assertLogs("ai_assistant.adapters.slack_socket", level="WARNING"):
            self.assertIsNone(worker._connect_safely())

        with self.assertLogs("ai_assistant.adapters.slack_socket", level="WARNING") as logs:
            worker._dispatch(SlackMessage("e1", CHANNEL_ID, "hi"))
        output = "\n".join(logs.output)
        self.assertIn("RuntimeError", output)
        self.assertNotIn("secret handler detail", output)
        self.assertEqual(replies, [_HANDLER_ERROR_REPLY])

        # Stop set during connect closes newly opened socket.
        ws_opened = _FakeWS([])
        worker._open_url = lambda _s: "wss://wss.slack.com/ok"

        def connect_and_stop(_u: str) -> _FakeWS:
            worker._stop.set()
            return ws_opened

        worker._connect = connect_and_stop
        self.assertIsNone(worker._connect_safely())
        self.assertTrue(ws_opened.closed)

        # Empty url returns None.
        worker._stop.clear()
        worker._open_url = lambda _s: None
        self.assertIsNone(worker._connect_safely())

        # Stream exception contained (both running and during shutdown).
        bad_ws = _FakeWS([RuntimeError("boom")])
        worker._active_ws = bad_ws
        with self.assertLogs("ai_assistant.adapters.slack_socket", level="WARNING"):
            worker._serve_connection(bad_ws)
        self.assertTrue(bad_ws.closed)
        self.assertIsNone(worker._active_ws)

        def fail_after_stop() -> str:
            worker._stop.set()
            msg = "closing"
            raise RuntimeError(msg)

        closing_ws = _FakeWS([])
        closing_ws.recv_text = fail_after_stop  # type: ignore[method-assign]
        worker._serve_connection(closing_ws)
        self.assertTrue(closing_ws.closed)

        # _serve_connection skips the loop when _stop is already set and leaves unrelated _active_ws.
        other_ws = _FakeWS([])
        idle_ws = _FakeWS([])
        worker._active_ws = other_ws
        worker._serve_connection(idle_ws)
        self.assertIs(worker._active_ws, other_ws)
        self.assertTrue(idle_ws.closed)

        # Close on unstarted worker with active ws & without thread.
        unstarted = SlackSocketWorker(_settings(), lambda _r, _ch: True, MagicMock())
        active_ws = _FakeWS([])
        unstarted._active_ws = active_ws
        self.assertTrue(unstarted.close())
        self.assertTrue(active_ws.closed)
        self.assertFalse(unstarted.start())

        # None frame exits _serve_connection cleanly.
        eof_ws = _FakeWS([None])
        unstarted._stop.clear()
        unstarted._serve_connection(eof_ws)

        # _run reconnect backoff path when connect returns None, and after a dropped stream.
        unstarted._stop.clear()

        def stop_on_connect() -> None:
            unstarted._stop.set()
            return None

        unstarted._connect_safely = stop_on_connect  # type: ignore[method-assign]
        unstarted._run()

        unstarted._stop.clear()
        first_ws = _FakeWS([None])
        connect_calls = 0

        def connect_once() -> _FakeWS | None:
            nonlocal connect_calls
            connect_calls += 1
            if connect_calls == 1:
                return first_ws
            unstarted._stop.set()
            return None

        unstarted._connect_safely = connect_once  # type: ignore[method-assign]
        unstarted._run()
        self.assertEqual(connect_calls, 2)

        # _run exits immediately without backoff when _stop is set during _serve_connection.
        unstarted._stop.clear()
        stopping_ws = _FakeWS([])

        def stop_during_serve() -> str | None:
            unstarted._stop.set()
            return None

        stopping_ws.recv_text = stop_during_serve  # type: ignore[method-assign]
        unstarted._connect_safely = lambda: stopping_ws  # type: ignore[method-assign]
        unstarted._run()
        self.assertTrue(stopping_ws.closed)

        # Stuck thread reports False from close().
        stuck = SlackSocketWorker(_settings(), lambda _r, _ch: True, MagicMock())
        thread = MagicMock()
        thread.is_alive.return_value = True
        stuck._thread = thread
        self.assertFalse(stuck.close(timeout_seconds=0.1))

    def test_composition_helper_gates_on_socket_mode_and_client(self) -> None:
        self.assertIsNone(_create_slack_socket_worker(_settings(app_token=""), MagicMock(), MagicMock()))
        self.assertIsNone(_create_slack_socket_worker(_settings(), None, MagicMock()))
        client = MagicMock()
        service = MagicMock()
        worker = _create_slack_socket_worker(_settings(), client, service)
        self.assertIsInstance(worker, SlackSocketWorker)
        self.assertIsInstance(worker._handler, SlackChatHandler)
        self.assertIs(worker._handler._service, service)


if __name__ == "__main__":
    unittest.main()

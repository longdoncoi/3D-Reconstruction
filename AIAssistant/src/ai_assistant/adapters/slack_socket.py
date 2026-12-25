"""Slack Socket Mode inbound adapter for two-way agent chat (ADR 0068).

Standard-library only (``socket``, ``ssl``, ``struct``, ``urllib``): opens an
outbound TLS WebSocket through ``apps.connections.open`` using
``SLACK_APP_TOKEN``, acknowledges every envelope immediately, filters events
through :func:`ai_assistant.domain.slack.parse_slack_envelope`, deduplicates
retried event ids, and dispatches accepted messages to the injected
:class:`~ai_assistant.ports.SlackMessageHandler`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import queue
import socket
import ssl
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ai_assistant.domain.slack import SlackMessage, parse_slack_envelope
from ai_assistant.ports import SlackMessageHandler
from ai_assistant.settings import SlackSettings

logger = logging.getLogger("ai_assistant.adapters.slack_socket")

SLACK_CONNECTIONS_OPEN_URL = "https://slack.com/api/apps.connections.open"
_MAX_OPEN_RESPONSE_BYTES = 65_536
_MAX_FRAME_BYTES = 512 * 1024
_MAX_HEADER_BYTES = 16_384
_RECV_TIMEOUT_SECONDS = 1.0
_RECONNECT_INTERVAL_SECONDS = 2.0
_DEDUP_WINDOW = 512
_USER_AGENT = "3D-Reconstruction-AIAssistant/3.0"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_HANDLER_ERROR_REPLY = "Xin lỗi, tôi không thể xử lý tin nhắn này ngay lúc này."
_OPCODE_TEXT = 0x1
_OPCODE_CLOSE = 0x8
_OPCODE_PING = 0x9
_OPCODE_PONG = 0xA


class _NoRedirect(HTTPRedirectHandler):
    """Never forward the app-level bearer token to a redirect target."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str,
    ) -> None:
        return None


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


class WebSocketLike(Protocol):
    """Minimal frame interface used by :class:`SlackSocketWorker`."""

    def recv_text(self) -> str | None: ...
    def send_text(self, text: str) -> None: ...
    def close(self) -> None: ...


class _SocketStream:
    """Bounded buffered reader/writer over one connected socket."""

    def __init__(self, sock: Any) -> None:
        self._sock = sock
        self._buf = bytearray()

    def read_exact(self, size: int) -> bytes:
        while len(self._buf) < size:
            chunk = self._sock.recv(max(4096, size - len(self._buf)))
            if not chunk:
                msg = "WebSocket connection closed unexpectedly"
                raise ConnectionError(msg)
            self._buf.extend(chunk)
        data = bytes(self._buf[:size])
        del self._buf[:size]
        return data

    def read_headers(self) -> bytes:
        marker = b"\r\n\r\n"
        while marker not in self._buf:
            if len(self._buf) >= _MAX_HEADER_BYTES:
                msg = "WebSocket handshake header exceeded limit"
                raise ValueError(msg)
            chunk = self._sock.recv(4096)
            if not chunk:
                msg = "WebSocket closed during handshake"
                raise ConnectionError(msg)
            self._buf.extend(chunk)
        end = self._buf.index(marker) + len(marker)
        header = bytes(self._buf[:end])
        del self._buf[:end]
        return header

    def send_all(self, data: bytes) -> None:
        self._sock.sendall(data)

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            logger.debug("WebSocket socket close failed", exc_info=True)


def _encode_client_frame(opcode: int, payload: bytes) -> bytes:
    """Encode one masked RFC 6455 client frame."""
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65_536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return bytes(header) + mask + masked


def _expected_accept_key(client_key: str) -> str:
    digest = hashlib.sha1(
        (client_key + _WS_GUID).encode("ascii"),
        usedforsecurity=False,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


def _validate_handshake(raw_header: bytes, client_key: str) -> None:
    lines = raw_header.decode("latin-1").split("\r\n")
    status_line = lines[0] if lines else ""
    if " 101 " not in f"{status_line} ":
        msg = "WebSocket handshake rejected"
        raise ValueError(msg)
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    expected = _expected_accept_key(client_key)
    if headers.get("sec-websocket-accept") != expected:
        msg = "WebSocket accept key mismatch"
        raise ValueError(msg)


class StdlibWebSocket:
    """Minimal TLS RFC 6455 client for Slack Socket Mode."""

    def __init__(self, sock: Any) -> None:
        self._stream = _SocketStream(sock)
        self._send_lock = threading.Lock()

    @classmethod
    def connect(cls, url: str, *, timeout: float = 10.0) -> StdlibWebSocket:
        parsed = urlparse(url)
        if parsed.scheme != "wss" or not parsed.hostname:
            msg = "Socket Mode URL must use wss://"
            raise ValueError(msg)
        port = parsed.port or 443
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        raw_sock = socket.create_connection((parsed.hostname, port), timeout=timeout)
        context = ssl.create_default_context()
        tls_sock = context.wrap_socket(raw_sock, server_hostname=parsed.hostname)
        try:
            tls_sock.settimeout(timeout)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            request = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {parsed.hostname}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                f"User-Agent: {_USER_AGENT}\r\n\r\n"
            ).encode("ascii")
            tls_sock.sendall(request)
            ws = cls(tls_sock)
            _validate_handshake(ws._stream.read_headers(), key)
            tls_sock.settimeout(_RECV_TIMEOUT_SECONDS)
        except Exception:
            tls_sock.close()
            raise
        else:
            return ws

    def send_text(self, text: str) -> None:
        frame = _encode_client_frame(_OPCODE_TEXT, text.encode("utf-8"))
        with self._send_lock:
            self._stream.send_all(frame)

    def _send_control(self, opcode: int, payload: bytes = b"") -> None:
        frame = _encode_client_frame(opcode, payload)
        with self._send_lock:
            self._stream.send_all(frame)

    def _read_payload_length(self, first_length: int) -> int:
        if first_length < 126:
            return first_length
        if first_length == 126:
            return int(struct.unpack("!H", self._stream.read_exact(2))[0])
        return int(struct.unpack("!Q", self._stream.read_exact(8))[0])

    def recv_text(self) -> str | None:
        while True:
            b0, b1 = self._stream.read_exact(2)
            opcode = b0 & 0x0F
            if b1 & 0x80:
                msg = "Unexpected masked frame from server"
                raise ValueError(msg)
            length = self._read_payload_length(b1 & 0x7F)
            if length > _MAX_FRAME_BYTES:
                msg = "WebSocket frame exceeded limit"
                raise ValueError(msg)
            payload = self._stream.read_exact(length) if length else b""
            if opcode == _OPCODE_CLOSE:
                return None
            if opcode == _OPCODE_PING:
                self._send_control(_OPCODE_PONG, payload)
                continue
            if opcode == _OPCODE_TEXT:
                return payload.decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self._send_control(_OPCODE_CLOSE)
        except Exception:
            logger.debug("WebSocket close frame skipped", exc_info=True)
        self._stream.close()


def open_socket_mode_url(
    settings: SlackSettings,
    open_request: Callable[..., Any] | None = None,
) -> str | None:
    """Request a short-lived ``wss://`` URL from ``apps.connections.open``."""
    if not settings.socket_mode_configured:
        logger.info("Slack Socket Mode skipped: not configured")
        return None
    opener = open_request or build_opener(_NoRedirect()).open
    token = settings.app_token
    request = Request(
        SLACK_CONNECTIONS_OPEN_URL,
        data=b"",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    try:
        with opener(request, timeout=settings.timeout_seconds) as response:
            payload = response.read(_MAX_OPEN_RESPONSE_BYTES + 1)
    except Exception as error:
        logger.warning(
            "Slack Socket Mode open failed: %s", _redact(str(error), token),
        )
        return None
    if len(payload) > _MAX_OPEN_RESPONSE_BYTES:
        logger.warning(
            "Slack Socket Mode open failed: response exceeded %d bytes",
            _MAX_OPEN_RESPONSE_BYTES,
        )
        return None
    return _parse_open_url(payload, token)


def _parse_open_url(payload: bytes, token: str) -> str | None:
    try:
        parsed = json.loads(payload.decode("utf-8", errors="replace"))
    except ValueError as error:
        logger.warning(
            "Slack Socket Mode open failed: invalid JSON: %s",
            _redact(str(error), token),
        )
        return None
    if not isinstance(parsed, dict) or parsed.get("ok") is not True:
        error_code = parsed.get("error", "") if isinstance(parsed, dict) else ""
        logger.warning(
            "Slack Socket Mode open rejected: error=%s",
            _redact(str(error_code), token),
        )
        return None
    url = parsed.get("url")
    if not isinstance(url, str) or not url.startswith("wss://"):
        logger.warning("Slack Socket Mode open returned an invalid URL")
        return None
    return url


class SlackSocketWorker:
    """Own the background Socket Mode thread and contain every failure."""

    def __init__(
        self,
        settings: SlackSettings,
        send: Callable[..., bool],
        handler: SlackMessageHandler,
        *,
        open_url: Callable[[SlackSettings], str | None] = open_socket_mode_url,
        connect: Callable[[str], WebSocketLike] = StdlibWebSocket.connect,
        reconnect_interval: float = _RECONNECT_INTERVAL_SECONDS,
        bot_user_id: str = "",
    ) -> None:
        self._settings = settings
        self._send = send
        self._handler = handler
        self._open_url = open_url
        self._connect = connect
        self._reconnect_interval = max(0.0, reconnect_interval)
        self._bot_user_id = bot_user_id
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._queue: queue.Queue[SlackMessage | None] = queue.Queue()
        self._active_ws: WebSocketLike | None = None
        self._seen_ids: deque[str] = deque(maxlen=_DEDUP_WINDOW)

    def start(self) -> bool:
        """Start the Socket Mode and dispatch threads once."""
        with self._lock:
            if self._thread is not None or self._stop.is_set():
                return False
            thread = threading.Thread(
                target=self._run, name="slack-inbound", daemon=True,
            )
            dispatch_thread = threading.Thread(
                target=self._run_dispatch, name="slack-dispatch", daemon=True,
            )
            self._thread = thread
            self._dispatch_thread = dispatch_thread
            dispatch_thread.start()
            thread.start()
        return True

    @staticmethod
    def _join_thread(thread: threading.Thread | None, deadline: float) -> bool:
        if thread is None:
            return True
        thread.join(max(0.0, deadline - time.monotonic()))
        return not thread.is_alive()

    def close(self, timeout_seconds: float = 5.0) -> bool:
        """Signal stop, close the active socket, and join with a bound."""
        self._stop.set()
        self._queue.put(None)
        with self._lock:
            ws = self._active_ws
            thread = self._thread
            dispatch_thread = self._dispatch_thread
        if ws is not None:
            ws.close()
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        reader_stopped = self._join_thread(thread, deadline)
        dispatch_stopped = self._join_thread(dispatch_thread, deadline)
        return reader_stopped and dispatch_stopped

    def _run_dispatch(self) -> None:
        while True:
            message = self._queue.get()
            if message is None or self._stop.is_set():
                return
            self._dispatch(message)

    def _run(self) -> None:
        while not self._stop.is_set():
            ws = self._connect_safely()
            if ws is None:
                self._stop.wait(self._reconnect_interval)
                continue
            self._serve_connection(ws)
            if not self._stop.is_set():
                self._stop.wait(self._reconnect_interval)

    def _connect_safely(self) -> WebSocketLike | None:
        try:
            url = self._open_url(self._settings)
            if not url or self._stop.is_set():
                return None
            ws = self._connect(url)
        except Exception as error:
            logger.warning(
                "Slack Socket Mode connect failed: %s", type(error).__name__,
            )
            return None
        with self._lock:
            if self._stop.is_set():
                ws.close()
                return None
            self._active_ws = ws
        return ws

    def _serve_connection(self, ws: WebSocketLike) -> None:
        try:
            while not self._stop.is_set():
                try:
                    raw = ws.recv_text()
                except TimeoutError:
                    continue
                if raw is None:
                    return
                if not self._handle_frame(ws, raw):
                    return
        except Exception as error:
            if not self._stop.is_set():
                logger.warning(
                    "Slack Socket Mode stream failed: %s", type(error).__name__,
                )
        finally:
            with self._lock:
                if self._active_ws is ws:
                    self._active_ws = None
            ws.close()

    def _handle_frame(self, ws: WebSocketLike, raw: str) -> bool:
        try:
            envelope = json.loads(raw)
        except ValueError:
            logger.warning("Slack Socket Mode received invalid JSON frame")
            return True
        envelope_id, envelope_type, message = parse_slack_envelope(
            envelope,
            allowed_channel_ids=self._settings.channel_ids,
            bot_user_id=self._bot_user_id,
        )
        if envelope_id is not None:
            ws.send_text(json.dumps({"envelope_id": envelope_id}))
        if envelope_type == "disconnect":
            return False
        if message is not None:
            message_key = (
                f"ts:{message.channel_id}:{message.ts}" if message.ts else ""
            )
            if self._remember_event(message.event_id, message_key):
                self._queue.put(message)
        return True

    def _remember_event(self, event_id: str, message_key: str = "") -> bool:
        if not event_id and not message_key:
            return True
        with self._lock:
            if message_key and message_key in self._seen_ids:
                return False
            if event_id and event_id in self._seen_ids:
                return False
            if event_id:
                self._seen_ids.append(event_id)
            if message_key:
                self._seen_ids.append(message_key)
        return True

    def _dispatch(self, message: SlackMessage) -> None:
        try:
            reply = self._handler.handle(message.channel_id, message.text)
        except Exception as error:
            logger.warning(
                "Slack inbound handler failed: %s", type(error).__name__,
            )
            reply = _HANDLER_ERROR_REPLY
        if not reply.strip():
            return
        try:
            self._send(reply, message.channel_id)
        except Exception as error:
            logger.warning(
                "Slack inbound reply failed: %s", type(error).__name__,
            )


__all__ = [
    "SLACK_CONNECTIONS_OPEN_URL",
    "SlackSocketWorker",
    "StdlibWebSocket",
    "WebSocketLike",
    "open_socket_mode_url",
]

"""HTTP redirect policy and per-client cooldowns for notification delivery."""
from __future__ import annotations

import math
import threading
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.request import HTTPRedirectHandler, build_opener


class NoRedirect(HTTPRedirectHandler):
    """Keep credentials and user content on the originally selected host."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str,
    ) -> None:
        return None


class NotificationHttpClient:
    """Keep the retry deadline and tracked-message state under one client lock."""

    def __init__(
        self,
        open_request: Callable[..., Any] | None,
        clock: Callable[[], float],
        wall_clock: Callable[[], datetime],
        sleep: Callable[[float], None],
    ) -> None:
        self._open = open_request or build_opener(NoRedirect()).open
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._rate_limited_until = 0.0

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

"""Configurable, key-free HTML web-search adapter."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, build_opener

from defusedxml import ElementTree

from ai_assistant.adapters.http_policy import NoRedirect
from ai_assistant.settings import WebSearchSettings

_VIETNAM = timezone(timedelta(hours=7))
_GOLD = "https://www.phuquygroup.vn/"
_FX = "https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx"


def _quote_source(endpoint: str, query: str) -> str:
    """Only the default public search may use direct, fixed quote feeds."""
    if endpoint != WebSearchSettings.from_env({}).endpoint:
        return ""
    text = " ".join(query.casefold().rstrip(" ?.").split())
    if re.fullmatch(r"giá vàng(?: miếng)?(?: sjc)?(?: hôm nay)?(?: là bao nhiêu)?", text):
        return _GOLD
    if re.fullmatch(r"t[ỉỷ] giá(?: hối đoái)? usd\s*/\s*vnd(?: hôm nay)?(?: là bao nhiêu)?", text):
        return _FX
    return ""


def _quote_rows(source: str, payload: str) -> list[dict[str, str]]:
    """Bind each quote to its issuer, units, buy/sell columns and local day."""
    if source == _GOLD:
        text = " ".join(unescape(re.sub(r"<[^>]+>", " ", payload)).split())
        stamp = re.search(r"cập nhật lần cuối lúc (\d\d:\d\d \d\d/\d\d/\d{4})", text)
        prices = re.search(r"Vàng miếng SJC ([\d,]+) ([\d,]+)\b", text)
        if not stamp or not prices or "Mua vào (VNĐ/Chỉ) Bán ra (VNĐ/Chỉ)" not in text:
            return []
        at = datetime.strptime(stamp[1], "%H:%M %d/%m/%Y")
        values = prices.groups()
        title = "Phú Quý – Vàng miếng SJC"
        detail = f"Mua vào {values[0]}, bán ra {values[1]} VNĐ/chỉ."
    else:
        feed = ElementTree.fromstring(payload)
        usd = feed.find("Exrate[@CurrencyCode='USD']")
        if usd is None:
            return []
        at = datetime.strptime(feed.findtext("DateTime") or "", "%m/%d/%Y %I:%M:%S %p")
        values = tuple(usd.get(key, "") for key in ("Buy", "Transfer", "Sell"))
        title = "Vietcombank – USD/VND"
        detail = f"Mua tiền mặt {values[0]}, mua chuyển khoản {values[1]}, bán {values[2]} VND/USD."
    if at.date() != datetime.now(_VIETNAM).date():
        return []
    if not all(re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d{2})?", v) for v in values):
        return []
    published = at.replace(tzinfo=_VIETNAM).isoformat()
    return [{"title": title, "url": source, "published_at": published,
             "snippet": f"{title}. {detail} Cập nhật {published}."}]


class WebSearchDisabledError(RuntimeError):
    """The deployment has no enabled outbound search endpoint."""

    def __init__(self, message: str = "Web search is disabled or not configured.") -> None:
        super().__init__(message)


class WebSearchResponseTooLargeError(RuntimeError):
    """The search endpoint exceeded the bounded response size."""

    def __init__(self, message: str = "Web search response exceeded the 1 MB size limit.") -> None:
        super().__init__(message)


class WebSearchChallengeError(RuntimeError):
    """The search endpoint returned an interactive bot challenge."""

    def __init__(
        self,
        message: str = (
            "Search endpoint returned an anti-bot challenge. "
            "Configure an alternative endpoint (e.g. SearXNG JSON API) via "
            "AI_WEB_SEARCH_ENDPOINT or disable web search with AI_WEB_SEARCH_ENABLED=0."
        ),
    ) -> None:
        super().__init__(message)


class _ResultParser(HTMLParser):
    """Extract DuckDuckGo-compatible result anchors and snippets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._field = ""
        self._href = ""
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in {"a", "div"}:
            return
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._field, self._href, self._text = "title", values.get("href") or "", []
        elif "result__snippet" in classes:
            self._field, self._text = "snippet", []

    def handle_data(self, data: str) -> None:
        if self._field:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._field == "title" and tag == "a":
            title = " ".join("".join(self._text).split())
            if title and self._href:
                self.results.append({"title": title, "url": _source_url(self._href), "snippet": ""})
            self._field, self._href, self._text = "", "", []
        elif self._field == "snippet" and tag in {"a", "div"}:
            snippet = " ".join("".join(self._text).split())
            if self.results and snippet:
                self.results[-1]["snippet"] = snippet
            self._field, self._text = "", []


def _source_url(value: str) -> str:
    """Unwrap DuckDuckGo's result redirect without following it."""
    parts = urlsplit(value)
    target = parse_qs(parts.query).get("uddg", [])
    return target[0] if target else value


def _validated_endpoint(endpoint: str) -> str:
    """Require an explicit HTTP(S) URL so env configuration cannot open file:// targets."""
    parts = urlsplit(endpoint)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        msg = "Web search endpoint must be an http:// or https:// URL"
        raise ValueError(msg)
    return endpoint


def _looks_like_challenge(html: str) -> bool:
    """Detect anti-bot challenge pages so zero results are not mistaken for absence."""
    lowered = html.casefold()
    return "anomaly-modal" in lowered or "challenge-form" in lowered


def _is_json_response(endpoint: str, response: Any) -> bool:
    """Detect SearXNG-style JSON search endpoints from URL query or response headers."""
    formats = parse_qs(urlsplit(endpoint).query).get("format", [])
    if any(value.lower() == "json" for value in formats):
        return True
    headers = getattr(response, "headers", None)
    content_type = headers.get("Content-Type", "") if headers is not None else ""
    return "json" in str(content_type).casefold()


def _parse_json_results(text: str) -> list[dict[str, str]]:
    """Extract normalized title/url/snippet entries from a SearXNG-compatible JSON body."""
    parsed = json.loads(text)
    raw_items = parsed.get("results", []) if isinstance(parsed, dict) else []
    results: list[dict[str, str]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title") or "").split())
        url = str(item.get("url") or "").strip()
        snippet = " ".join(str(item.get("content") or item.get("snippet") or "").split())
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


class HtmlWebSearchClient:
    """Search client whose network and limits are supplied by configuration."""

    def __init__(self, settings: WebSearchSettings,
                 open_request: Callable[..., Any] | None = None) -> None:
        self._settings = settings
        self._open = open_request or build_opener(NoRedirect()).open

    @property
    def enabled(self) -> bool:
        """Whether outbound search is enabled and configured."""
        return bool(self._settings.enabled and self._settings.endpoint)

    def search(self, query: str, *, max_results: int) -> list[dict[str, str]]:
        if not self.enabled:
            raise WebSearchDisabledError
        endpoint = _validated_endpoint(self._settings.endpoint)
        source = _quote_source(endpoint, query)
        body = urlencode({"q": query}).encode("utf-8")
        request = Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": self._settings.user_agent,
            },
            method="POST",
        )
        if source:
            request = Request(source, headers={"User-Agent": self._settings.user_agent})
        with self._open(request, timeout=self._settings.timeout_seconds) as response:
            payload = response.read(1_000_001)
            is_json = _is_json_response(endpoint, response)
        if len(payload) > 1_000_000:
            raise WebSearchResponseTooLargeError
        html = payload.decode("utf-8", errors="replace")
        limit = min(max_results, self._settings.max_results)
        if source:
            return _quote_rows(source, html)[:limit]
        if is_json:
            return _parse_json_results(html)[:limit]
        parser = _ResultParser()
        parser.feed(html)
        if not parser.results and _looks_like_challenge(html):
            raise WebSearchChallengeError
        return parser.results[:limit]


__all__ = ["HtmlWebSearchClient"]

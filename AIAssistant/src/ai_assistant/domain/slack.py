"""Pure inbound Slack message contracts, event parsing and chunking (ADR 0068)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

#: Safe per-message text chunk limit well below Slack's truncation threshold.
SLACK_MAX_MESSAGE_LENGTH = 4000
_ACCEPTED_EVENT_TYPES = frozenset({"message", "app_mention"})
_MENTION_PREFIX_RE = re.compile(r"^(?:<@[A-Z0-9]+>\s*)+")


@dataclass(frozen=True, slots=True)
class SlackMessage:
    """One authorized inbound text message accepted from Slack Socket Mode."""

    event_id: str
    channel_id: str
    text: str
    ts: str = ""


def split_slack_message(
    text: str, *, limit: int = SLACK_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Split one reply into ordered chunks that each fit Slack's limit.

    Prefers a newline boundary, then a space boundary, and only then a hard
    cut. Every character is preserved in order (``"".join(chunks) == text``).
    """
    if limit <= 0:
        msg = "Slack message limit must be positive"
        raise ValueError(msg)
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = window.rfind("\n")
        if cut <= 0:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        chunks.append(remaining)
    return chunks


def _extract_event_text(event: dict[str, Any], event_type: str) -> str | None:
    raw = event.get("text")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if event_type == "app_mention":
        text = _MENTION_PREFIX_RE.sub("", text).strip()
    return text or None


def _is_human_channel_event(
    event: dict[str, Any],
    *,
    allowed_channel_ids: frozenset[str],
    bot_user_id: str,
) -> tuple[str, str] | None:
    event_type = event.get("type")
    if event_type not in _ACCEPTED_EVENT_TYPES:
        return None
    channel = event.get("channel")
    if not isinstance(channel, str) or channel not in allowed_channel_ids:
        return None
    if event.get("bot_id") or event.get("subtype"):
        return None
    if bot_user_id and event.get("user") == bot_user_id:
        return None
    return str(event_type), channel


def parse_slack_envelope(
    envelope: object,
    *,
    allowed_channel_id: str = "",
    allowed_channel_ids: tuple[str, ...] | frozenset[str] = (),
    bot_user_id: str = "",
) -> tuple[str | None, str, SlackMessage | None]:
    """Parse one Socket Mode frame into ``(envelope_id, type, message)``.

    Non-matching channels, bot messages, message subtypes and blank texts
    still return their ``envelope_id`` so the worker ACKs them and Slack stops
    retrying delivery.
    """
    if not isinstance(envelope, dict):
        return None, "", None
    raw_id = envelope.get("envelope_id")
    envelope_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
    raw_type = envelope.get("type")
    envelope_type = raw_type if isinstance(raw_type, str) else ""
    if envelope_type != "events_api":
        return envelope_id, envelope_type, None
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        return envelope_id, envelope_type, None
    event = payload.get("event")
    if not isinstance(event, dict):
        return envelope_id, envelope_type, None
    allowed = (
        frozenset(allowed_channel_ids)
        if allowed_channel_ids
        else frozenset((allowed_channel_id,) if allowed_channel_id else ())
    )
    accepted = _is_human_channel_event(
        event, allowed_channel_ids=allowed, bot_user_id=bot_user_id,
    )
    if accepted is None:
        return envelope_id, envelope_type, None
    event_type, channel_id = accepted
    text = _extract_event_text(event, event_type)
    if text is None:
        return envelope_id, envelope_type, None
    raw_event_id = payload.get("event_id")
    event_id = (
        raw_event_id.strip()
        if isinstance(raw_event_id, str) and raw_event_id.strip()
        else (envelope_id or "")
    )
    raw_ts = event.get("ts")
    ts = raw_ts.strip() if isinstance(raw_ts, str) else ""
    return (
        envelope_id,
        envelope_type,
        SlackMessage(
            event_id=event_id,
            channel_id=channel_id,
            text=text,
            ts=ts,
        ),
    )


__all__ = [
    "SLACK_MAX_MESSAGE_LENGTH",
    "SlackMessage",
    "parse_slack_envelope",
    "split_slack_message",
]

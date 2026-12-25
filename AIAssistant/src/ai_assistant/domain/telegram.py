"""Pure inbound Telegram message contracts and reply chunking (ADR 0066)."""
from __future__ import annotations

from dataclasses import dataclass

#: Telegram's Bot API limit for one ``sendMessage`` ``text`` field.
TELEGRAM_MAX_MESSAGE_LENGTH = 4096


@dataclass(frozen=True, slots=True)
class TelegramMessage:
    """One authorized inbound text message accepted from ``getUpdates``."""

    update_id: int
    chat_id: str
    text: str


def split_telegram_message(
    text: str, *, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Split one reply into ordered chunks that each fit Telegram's limit.

    Prefers a newline boundary, then a space boundary, and only then a hard
    cut. Every character is preserved in order (``"".join(chunks) == text``)
    so an answer is never silently truncated.
    """
    if limit <= 0:
        msg = "Telegram message limit must be positive"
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


__all__ = ["TELEGRAM_MAX_MESSAGE_LENGTH", "TelegramMessage", "split_telegram_message"]

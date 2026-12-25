"""Agent-backed handler for authorized inbound Telegram chat messages (ADR 0066).

The transport adapter owns polling and authorization. This handler only turns
one accepted message into one Agent run, using a stable per-chat session id
and the local desktop memory owner, then returns the run's final answer.
"""
from __future__ import annotations

from ..domain.memory import DEFAULT_MEMORY_OWNER
from .models import AgentExecuteRequest
from .service import AgentService, latest_final_answer

EMPTY_REPLY = "Agent đã kết thúc mà chưa có câu trả lời."


def telegram_session_id(chat_id: str) -> str:
    """Stable bounded session id for one Telegram chat."""
    return f"telegram:{chat_id}"[:128]


class TelegramChatHandler:
    """Route one authorized Telegram message through :class:`AgentService`."""

    def __init__(self, agent_service: AgentService) -> None:
        self._service = agent_service

    def handle(self, chat_id: str, text: str) -> str:
        session_id = telegram_session_id(chat_id)
        result = self._service.execute(
            AgentExecuteRequest(
                task=text, session_id=session_id, temperature=0.3, language="vi",
            ),
            owner=DEFAULT_MEMORY_OWNER,
            client_host="telegram",
        )
        answer = latest_final_answer(result.get("steps"))
        return answer or EMPTY_REPLY


__all__ = ["EMPTY_REPLY", "TelegramChatHandler", "telegram_session_id"]

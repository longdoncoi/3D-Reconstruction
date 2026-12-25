"""Agent-backed handler for authorized inbound Slack chat messages (ADR 0068).

The Socket Mode adapter owns connection lifecycle, ACK frames and channel
authorization. This handler turns one accepted message into one Agent run,
using a stable per-channel session id and the local desktop memory owner, then
returns the run's final answer.
"""
from __future__ import annotations

from ..domain.memory import DEFAULT_MEMORY_OWNER
from .models import AgentExecuteRequest
from .service import AgentService, latest_final_answer

EMPTY_REPLY = "Agent đã kết thúc mà chưa có câu trả lời."


def slack_session_id(channel_id: str) -> str:
    """Stable bounded session id for one Slack channel."""
    return f"slack:{channel_id}"[:128]


class SlackChatHandler:
    """Route one authorized Slack message through :class:`AgentService`."""

    def __init__(self, agent_service: AgentService) -> None:
        self._service = agent_service

    def handle(self, channel_id: str, text: str) -> str:
        session_id = slack_session_id(channel_id)
        result = self._service.execute(
            AgentExecuteRequest(
                task=text, session_id=session_id, temperature=0.3, language="vi",
            ),
            owner=DEFAULT_MEMORY_OWNER,
            client_host="slack",
        )
        answer = latest_final_answer(result.get("steps"))
        return answer or EMPTY_REPLY


__all__ = ["EMPTY_REPLY", "SlackChatHandler", "slack_session_id"]

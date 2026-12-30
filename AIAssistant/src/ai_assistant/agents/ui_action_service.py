"""UI action continuation service for desktop acknowledgement workflow.

Extracted from ``AgentService`` (ADR 0004) to separate the desktop UI action
continuation lifecycle from the main execution path. Owns: UI action result
processing, queued action chaining, and LangGraph resume after desktop ack.

All shared run wiring (LLM, tools, supervisor, observability) lives in
:class:`~ai_assistant.agents.context.AgentRunContext`; this service only
supplies the per-invocation arguments.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from ..domain.errors import AuthorizationError, NotFoundError, UnprocessableRequestError
from ..domain.notifications import NotificationStatus
from ..observability.tracing import attach_inbound_traceparent
from ..orchestration.state import Step
from ..orchestration.supervisor import audit as audit_agent
from ..orchestration.supervisor import verify_result
from ..tools.action_manifest import validate_action_params
from .context import RESUME_ACTION_ID, ContextService, append_tool_result_turn
from .ids import generate_action_id
from .models import AgentUiActionResultRequest

logger = logging.getLogger("ai_assistant.agents.ui_action_service")


class UIActionService(ContextService):
    """Domain service for desktop UI action continuation.

    Handles: UI action result processing, queued action chaining (multi-step
    desktop workflows), and LangGraph resume with the desktop ack injected
    into the message history. The shared constructor and accessors come from
    :class:`~ai_assistant.agents.context.ContextService`.
    """

    def ui_action_result(self, request: AgentUiActionResultRequest) -> dict[str, Any]:
        """Process a desktop UI action result and continue the agent workflow."""
        with self._ctx.pending_lock:
            action = self._take_pending(request.request_id)
            # The ack resumes the run that parked the action, so it is bound to
            # that run's session exactly like ``ApprovalService.approve``: the
            # request id alone is a capability that a stale or queued client
            # action could redeem in the wrong session. A missing id is a
            # mismatch, never a pass, and a mismatch does *not* spend the
            # capability — the owning session can still acknowledge it.
            unauthorized = False
            if action is not None and not action.get("ui_ack"):
                self._ctx.pending_actions[request.request_id] = action
                action = None
            if action is not None and action.get("ui_ack"):
                if request.session_id != action.get("session_id"):
                    self._ctx.pending_actions[request.request_id] = action
                    action = None
                    unauthorized = True
            self._save_pending()
        if unauthorized:
            msg = "UI action result does not belong to this session"
            raise AuthorizationError(msg)
        if action is None or not action.get("ui_ack"):
            msg = "Unknown or expired UI action request"
            raise NotFoundError(msg)

        params = action["params"]
        owner = action["owner"]
        # Plugin metadata cannot turn a failed ACK into a successful action.
        success = (request.success and request.result.get("success", True) is True
                   and request.result.get("action", params["action"]) == params["action"]
                   and not request.result.get("error"))
        result = {**request.result, "success": success, "action": params["action"]}
        steps: list[Step] = [{
            "type": "tool_result",
            "tool": "application_action",
            "request_id": request.request_id,
            "result": result,
            "iteration": action.get("iteration", 0),
        }]

        # Verify under the same specialist that was selected at dispatch.
        delegation = self._ctx.delegate_fn(
            action["task"], action["session_id"], "application_action", params,
            prefer_code=False,
        )
        verification = verify_result(delegation, result)
        audit_agent("tool_verified", delegation, **verification)
        steps.append({
            "type": "verification",
            "tool": "application_action",
            "result": verification,
            "iteration": action.get("iteration", 0),
        })

        next_actions = action.get("next_actions") or []
        if success and isinstance(next_actions, list) and next_actions:
            return self._chain_next_action(action, steps, next_actions, owner=owner)

        return self._finalize(action, steps, success, owner=owner)

    # ── Private helpers ─────────────────────────────────────────────────────

    def _chain_next_action(
        self,
        action: dict[str, Any],
        steps: list[Step],
        next_actions: list[dict[str, Any]],
        *,
        owner: str,
    ) -> dict[str, Any]:
        """Queue the next UI action in a multi-step desktop workflow."""
        queued = next_actions[0]
        if not isinstance(queued, dict):
            msg = "Invalid queued UI action"
            raise UnprocessableRequestError(msg)
        next_params, error = validate_action_params(queued)
        if error is not None or next_params is None:
            raise UnprocessableRequestError(str(error or "Invalid queued UI action"))
        next_request_id = generate_action_id()
        next_params["request_id"] = next_request_id
        all_steps = action.get("steps", []) + steps + [{
            "type": "tool_call", "tool": "application_action", "params": next_params,
            "iteration": action.get("iteration", 0) + 1,
        }]
        with self._ctx.pending_lock:
            self._ctx.pending_actions[next_request_id] = {
                "ui_ack": True, "params": next_params, "task": action["task"],
                "session_id": action["session_id"], "steps": all_steps,
                "messages": action.get("messages", []), "next_actions": next_actions[1:],
                "iteration": action.get("iteration", 0) + 1,
                "temperature": action.get("temperature", 0.3),
                "language": action.get("language", "vi"), "created_at": time.time(),
                # The queued step resumes in the same tenant as the run that
                # planned it (ADR 0043).
                "owner": owner,
                "traceparent": action.get("traceparent"),
            }
            self._save_pending()
        self._ctx.lifecycle_notifier().status(
            status=NotificationStatus.WAITING,
            task_id=action["session_id"],
            task=action.get("task", ""),
        )
        return {
            "status": "pending_ui_action", "session_id": action["session_id"],
            "request_id": next_request_id, "prior_step_count": len(action.get("steps", [])),
            "steps": all_steps,
            "ui_action": {"request_id": next_request_id, "action": next_params["action"], "params": next_params},
        }

    def _finalize(
        self,
        action: dict[str, Any],
        steps: list[Step],
        success: bool,
        *,
        owner: str,
    ) -> dict[str, Any]:
        """Finalize the UI action workflow, optionally resuming LangGraph."""
        if action.get("messages") and self._ctx.resume_available(require_llm_ready=True):
            return self._resume_langgraph(action, steps, success, owner=owner)

        content = (f"Đã thực thi {action['params']['action']}." if success
                   else f"Không thể thực thi {action['params']['action']}: unknown error")
        steps.append({"type": "final_answer", "content": content})
        all_steps = action.get("steps", []) + steps
        self._ctx.task_coordinator.finish(action["session_id"], success=success)
        retry_idx_stored = action.get("retry_message_index")
        result: dict[str, Any] = {
            "status": "completed" if success else "failed",
            "session_id": action["session_id"],
            "request_id": action.get("request_id", ""),
            "prior_step_count": len(action.get("steps", [])),
            "steps": all_steps,
            **({"retry_message_index": retry_idx_stored} if retry_idx_stored is not None else {}),
        }
        # A desktop workflow that ends without a graph resume is still a
        # completed run and is remembered under the same owner (ADR 0043).
        self._ctx.consolidate_completed(
            result, task=action["task"], session_id=action["session_id"], owner=owner,
        )
        notifier = self._ctx.lifecycle_notifier()
        if success:
            notifier.completed(
                task_id=action["session_id"],
                task=action.get("task", ""),
                duration_seconds=0.0,
                steps=all_steps,
            )
        else:
            notifier.alert(
                task_id=action["session_id"],
                error=RuntimeError(content),
                error_type="UI_ACTION_FAILED",
                component="Desktop UI",
                suggested_action=(
                    "Kiểm tra ứng dụng đích.",
                    "Thử lại thao tác giao diện.",
                ),
            )
        return result

    def _resume_langgraph(
        self,
        action: dict[str, Any],
        steps: list[Step],
        success: bool,
        *,
        owner: str,
    ) -> dict[str, Any]:
        """Resume LangGraph after a desktop UI action acknowledgement."""
        from .prompts import build_agent_system_prompt

        self._ctx.lifecycle_notifier().status(
            status=NotificationStatus.RUNNING,
            task_id=action["session_id"],
            task=action.get("task", ""),
            progress=50,
        )
        messages = action["messages"]
        append_tool_result_turn(
            messages, "application_action", action["params"],
            {"success": success, "action": action["params"]["action"]},
            lead="Tool `application_action` returned:",
            tail=(
                "Phân tích kết quả. NẾU kế hoạch của bạn CÒN bước tiếp theo, hãy bắt buộc "
                "GỌI TOOL cho bước đó ngay lập tức (KHÔNG HỎI LẠI NGƯỜI DÙNG). Nếu đã "
                "hoàn thành toàn bộ, đưa ra thông báo kết thúc."
            ),
        )

        system_prompt = (messages[0]["content"] if messages and messages[0].get("role") == "system"
                         else build_agent_system_prompt(self._ctx.tool_registry, language=action.get("language", "vi")))
        with attach_inbound_traceparent(action.get("traceparent")):
            return self._ctx.run(
                system_prompt=system_prompt,
                task=action["task"],
                session_id=action["session_id"],
                temperature=action["temperature"],
                language=action.get("language", "vi"),
                request_started=time.monotonic(),
                owner=owner,
                initial_messages=messages,
                initial_steps=action.get("steps", []) + steps,
                initial_iteration=action.get("iteration", 0),
                resume_with_reflection=True,
                prior_step_count=len(action.get("steps", [])),
                generate_action_id_fn=RESUME_ACTION_ID,
            )


__all__ = ["UIActionService"]

"""Unit tests for the approval and desktop-ack resume paths (ADR 0004/0012).

These are the business-logic halves of ``ApprovalService`` and
``UIActionService`` that the ``AgentRunContext`` consolidation (ADR 0012)
touched: the HITL approve/reject lifecycle, the single-use grant issuance, the
multi-step desktop action chaining, and the LangGraph resume hand-off. Each
asserts on the observable result and on the wiring the service hands the
shared runner.
"""
from __future__ import annotations

import sys
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ai_assistant.adapters.persistence import PendingActionStore
from ai_assistant.agents import context as agents_context
from ai_assistant.agents.approval_service import ApprovalService
from ai_assistant.agents.models import (
    AgentApproveRequest,
    AgentUiActionResultRequest,
)
from ai_assistant.agents.ui_action_service import UIActionService
from ai_assistant.application.memory import MemoryService
from ai_assistant.domain.errors import (
    AuthorizationError,
    NotFoundError,
    UnprocessableRequestError,
)
from ai_assistant.domain.memory import DEFAULT_MEMORY_OWNER

# A desktop action id that validates with no required parameters, used by the
# multi-step chaining tests below.
VALID_ACTION = "admin.change_avatar"


def _llm() -> MagicMock:
    llm = MagicMock()
    llm.llm = MagicMock()
    return llm


class _MemoryStore:
    """The write half of ``LongTermMemoryPort`` used by the resume tests."""

    def __init__(self) -> None:
        self.added: list[dict] = []

    def add(self, record: dict) -> None:
        self.added.append(record)


def _memory() -> tuple[MemoryService, _MemoryStore]:
    store = _MemoryStore()
    return MemoryService(store, owner=DEFAULT_MEMORY_OWNER), store  # type: ignore[arg-type]


def _approval_action(**over) -> dict:
    from tests.contract.test_five_cases import Harness

    labels = {"viewer.load_2d": "Tải ảnh 2D", "viewer.load_3d": "Tải mô hình 3D",
              "viewer.load_dicom": "Load DICOM"}
    label = labels.get(over.get("params", {}).get("action"), "Thời gian làm việc")
    state = Harness([label], needs_approval=lambda _: True).turn()
    pending = state["pending_tool"]
    action = {
        "owner": DEFAULT_MEMORY_OWNER,
        "tool": pending["tool"], "params": pending["params"],
        "session_id": "sess-1", "task": label, "messages": [], "steps": state["steps"],
        "iteration": 2, "temperature": 0.3, "approval_scope": "scope-1",
    }
    over.pop("params", None)
    action.update(over)
    return action


def _ui_action(**over) -> dict:
    action = {
        "owner": DEFAULT_MEMORY_OWNER,
        "ui_ack": True,
        "params": {"action": VALID_ACTION},
        "task": "change avatar",
        "session_id": "sess-2",
        "steps": [{"type": "plan", "content": "step"}],
        "messages": [],
        "next_actions": [],
        "iteration": 1,
        "temperature": 0.3,
        "language": "vi",
    }
    action.update(over)
    return action


class _ServiceFixture(unittest.TestCase):
    """Shared wiring: an in-memory pending store and a fake LLM."""

    def setUp(self) -> None:
        self.store = PendingActionStore("")
        self.lock = threading.Lock()


class ApprovalServiceLifecycleTests(_ServiceFixture):
    """The HITL approve/reject lifecycle."""

    def _service(self, gateway=None, **over) -> ApprovalService:
        return ApprovalService(
            llm_runtime=_llm(), pending_actions=self.store,
            pending_lock=self.lock, tool_gateway=gateway, **over,
        )

    def test_shared_wiring_properties_surface_the_injected_objects(self) -> None:
        llm, gateway, registry = _llm(), MagicMock(), MagicMock()
        svc = ApprovalService(
            llm_runtime=llm, pending_actions=self.store, pending_lock=self.lock,
            tool_gateway=gateway, tool_registry=registry,
        )
        self.assertIs(svc.llm_runtime, llm)
        self.assertIs(svc.pending_actions, self.store)
        self.assertIs(svc.pending_lock, self.lock)
        self.assertIs(svc.tool_gateway, gateway)
        self.assertIs(svc.tool_registry, registry)
        self.assertIsNotNone(svc.task_coordinator)

    def test_approve_unknown_action_raises_not_found(self) -> None:
        with self.assertRaises(NotFoundError):
            self._service().approve(AgentApproveRequest(action_id="ghost", approved=True))

    def test_approve_cancelled_session_short_circuits(self) -> None:
        self.store["a-1"] = _approval_action()
        svc = self._service()
        svc.task_coordinator.start("sess-1", task="t")
        svc.task_coordinator.cancel("sess-1")
        out = svc.approve(AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1"))
        self.assertEqual(out["status"], "cancelled")
        self.assertEqual(out["action_id"], "a-1")
        # The cancelled branch must not leave a stale pending entry behind.
        self.assertNotIn("a-1", self.store)

    def test_approve_wrong_session_is_rejected_and_restored(self) -> None:
        self.store["a-1"] = _approval_action()
        svc = self._service()
        with self.assertRaises(AuthorizationError):
            svc.approve(AgentApproveRequest(action_id="a-1", approved=True, session_id="other"))
        # A failed authorisation must put the pending action back, not drop it.
        self.assertIn("a-1", self.store)

    def test_approve_missing_session_is_rejected(self) -> None:
        self.store["a-1"] = _approval_action()
        with self.assertRaises(AuthorizationError):
            self._service().approve(AgentApproveRequest(action_id="a-1", approved=True, session_id=""))

    def test_reject_returns_rejected_status_and_step(self) -> None:
        self.store["a-1"] = _approval_action()
        out = self._service().approve(
            AgentApproveRequest(action_id="a-1", approved=False, session_id="sess-1")
        )
        self.assertEqual(out["status"], "rejected")
        self.assertEqual(out["approval_scope"], "scope-1")
        self.assertEqual(out["prior_step_count"], 1)
        self.assertEqual(out["steps"][-1]["type"], "tool_result")
        self.assertTrue(out["steps"][-1]["result"]["rejected"])


class ApprovalExecutionTests(_ServiceFixture):
    """Grant issuance, execution, and the completed/resume fork."""

    def _service(self, gateway, *, graph: bool = True, **over) -> ApprovalService:
        svc = ApprovalService(
            llm_runtime=_llm(), pending_actions=self.store,
            pending_lock=self.lock, tool_gateway=gateway, **over,
        )
        if not graph:
            # No graph engine wired => the resume branch is skipped and the
            # service returns the completed envelope directly.
            svc._ctx = replace(svc._ctx, local_agent_graph=None)
        return svc

    def test_execute_without_gateway_reports_runtime_unconfigured(self) -> None:
        self.store["a-1"] = _approval_action()
        with patch.object(agents_context, "run_langgraph_agent", return_value={}):
            out = self._service(None, graph=False).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        self.assertEqual(out["status"], "completed")
        # The tool step records the unconfigured-runtime error rather than
        # pretending the tool ran.
        tool_step = next(s for s in out["steps"] if s["type"] == "tool_result")
        self.assertEqual(tool_step["result"]["error_code"], "runtime_unconfigured")

    def test_legacy_or_altered_approval_cannot_spend_a_grant(self):
        from copy import deepcopy

        from ai_assistant.orchestration.workflow import can_approve

        gateway = MagicMock()
        svc = self._service(gateway)
        pending = _approval_action()
        self.assertTrue(can_approve(pending))
        old = dict(pending, steps=[{"type": "plan", "steps": ["read"]}], tool="read_file")
        expired = deepcopy(pending)
        expired["steps"][-1]["spec"]["started_at"] = 1
        replayed = deepcopy(pending)
        replayed["steps"].insert(0, {"type": "reflection", "plan_step_index": 0, "result": {"passed": True}})
        for stale in (old, expired, replayed, dict(pending, steps=[]), dict(pending, tool="read_file"),
                      dict(pending, params={"query": "changed"}), dict(pending, task="other")):
            self.store["old"] = stale
            out = svc.approve(AgentApproveRequest(action_id="old", approved=True, session_id="sess-1"))
            self.assertEqual(out["status"], "rejected")
            self.assertIn("gửi lại", out["steps"][-1]["result"]["message"])
            self.assertNotIn("old", self.store)
        gateway.issue_approval_grant.assert_not_called()
        gateway.execute_approved.assert_not_called()

    def test_issued_two_single_use_grants_bound_to_the_run(self) -> None:
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"success": True}
        self.store["a-1"] = _approval_action()
        with patch.object(agents_context, "run_langgraph_agent", return_value={}):
            self._service(gateway, graph=False).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        self.assertEqual(gateway.issue_approval_grant.call_count, 2)
        tool, params, run_token = gateway.issue_approval_grant.call_args_list[0].args
        direct_token = gateway.issue_approval_grant.call_args_list[1].args[2]
        self.assertEqual((tool, params), ("rag_search", {"query": "Thời gian làm việc"}))
        # The grants are opaque and independent: neither is derived from the
        # action id, and the direct execution spends exactly the second one.
        self.assertTrue(run_token.startswith("grant-"))
        self.assertTrue(direct_token.startswith("grant-"))
        self.assertNotEqual(run_token, direct_token)
        gateway.execute_approved.assert_called_once_with(
            "rag_search", {"query": "Thời gian làm việc"}, direct_token
        )

    def test_direct_approved_call_is_traced_without_arguments(self):
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"content": "private"}
        self.store["a-1"] = _approval_action()
        trace = MagicMock()
        trace.return_value.__enter__.return_value = {}
        service = self._service(gateway, graph=False)
        service._ctx = replace(service._ctx, span_fn=trace)
        service.approve(
            AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
        )
        trace.assert_called_once()
        self.assertEqual(trace.call_args.args[0], "agent.tool.rag_search")
        self.assertEqual(trace.call_args.kwargs["run_type"], "tool")
        self.assertEqual(trace.call_args.kwargs["trace_inputs"], {"tool": "rag_search"})
        self.assertEqual(
            trace.call_args.kwargs["trace_metadata"],
            {"tool": "rag_search", "tool_name": "rag_search"},
        )
        self.assertEqual(trace.call_args.kwargs["tool_name"], "rag_search")
        self.assertEqual(trace.return_value.__enter__.return_value["outputs"], {"success": True})

    def test_direct_approved_desktop_action_trace_qualifies_action_id(self):
        for action in ("viewer.load_2d", "viewer.load_3d", "viewer.load_dicom"):
            with self.subTest(action=action):
                gateway = MagicMock()
                gateway.execute_approved.return_value = {"success": True, "action": action}
                self.store["a-1"] = _approval_action(
                    tool="application_action", params={"action": action},
                )
                trace = MagicMock()
                trace.return_value.__enter__.return_value = {}
                service = self._service(gateway, graph=False)
                service._ctx = replace(service._ctx, span_fn=trace)
                out = service.approve(
                    AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
                )
                qualified = f"application_action:{action}"
                trace.assert_called_once()
                self.assertEqual(trace.call_args.args[0], f"agent.tool.{qualified}")
                self.assertEqual(trace.call_args.kwargs["run_type"], "tool")
                self.assertEqual(trace.call_args.kwargs["trace_inputs"], {"tool": qualified})
                self.assertEqual(
                    trace.call_args.kwargs["trace_metadata"],
                    {"tool": qualified, "tool_name": qualified},
                )
                self.assertEqual(trace.call_args.kwargs["tool_name"], qualified)
                gateway.issue_approval_grant.assert_any_call(
                    "application_action", {"action": action, "request_id": ANY}, ANY
                )
                tool_step = next(s for s in out["steps"] if s["type"] == "tool_result")
                self.assertEqual(tool_step["tool"], "application_action")

    def test_approved_result_appends_tool_and_verification_steps(self) -> None:
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"content": "notes"}
        self.store["a-1"] = _approval_action()
        with patch.object(agents_context, "run_langgraph_agent", return_value={}):
            out = self._service(gateway, graph=False).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        types = [s["type"] for s in out["steps"]]
        self.assertEqual(types, ["tool_call", "tool_result", "verification"])
        self.assertEqual(out["prior_step_count"], 1)
        self.assertEqual(out["steps"][1]["result"], {"content": "notes"})

    def test_huge_tool_result_is_truncated_in_resumed_message(self) -> None:
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"content": "x" * 9000}
        self.store["a-1"] = _approval_action()
        with patch.object(agents_context, "run_langgraph_agent", return_value={}) as runner:
            self._service(gateway).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        messages = runner.call_args.kwargs["initial_messages"]
        last = messages[-1]["content"]
        self.assertIn("[truncated]", last)
        self.assertLess(len(last), 9000)

    def test_resume_fork_hands_the_runner_its_approval_context(self) -> None:
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"ok": True}
        self.store["a-1"] = _approval_action()
        with patch.object(agents_context, "run_langgraph_agent", return_value={"status": "completed"}) as runner:
            self._service(gateway).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        kwargs = runner.call_args.kwargs
        self.assertTrue(kwargs["approval_granted"])
        self.assertEqual(kwargs["approval_scope"], "scope-1")
        self.assertEqual(
            kwargs["approval_token"],
            gateway.issue_approval_grant.call_args_list[0].args[2],
        )
        self.assertTrue(kwargs["granted_fingerprint"])
        self.assertEqual(kwargs["initial_iteration"], 2)
        self.assertEqual(kwargs["prior_step_count"], 1)
        # Resume keeps the real validator (a resumed run may emit new calls,
        # review 27) and swaps in only the empty action-id generator.
        self.assertIs(kwargs["generate_action_id_fn"], agents_context.RESUME_ACTION_ID)
        self.assertIn({"type": "approval_granted", "scope_id": "scope-1",
                       "tool": "rag_search", "action_id": "a-1"}, kwargs["initial_steps"])

    def test_resume_reuses_the_system_message_as_prompt(self) -> None:
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"ok": True}
        self.store["a-1"] = _approval_action(
            messages=[{"role": "system", "content": "you are terse"}],
        )
        with patch.object(agents_context, "run_langgraph_agent", return_value={}) as runner:
            self._service(gateway).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        self.assertEqual(runner.call_args.kwargs["system_prompt"], "you are terse")

    def test_resume_consolidates_under_the_parked_owner(self) -> None:
        """The approval may arrive in another request, so the run's tenant
        must travel on the parked action and reach consolidation (ADR 0043)."""
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"ok": True}
        self.store["a-1"] = _approval_action(owner="tenant-a")
        memory, memory_store = _memory()
        with patch.object(agents_context, "run_langgraph_agent", return_value={
            "status": "completed",
            "steps": [{"type": "final_answer", "content": "done"}],
        }) as runner:
            out = self._service(gateway, memory_service=memory).approve(
                AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1")
            )
        self.assertEqual(out["status"], "completed")
        self.assertEqual(runner.call_args.kwargs["owner"], "tenant-a")
        self.assertEqual([record["owner"] for record in memory_store.added], ["tenant-a"])

    def test_a_no_graph_approval_still_consolidates_the_run(self) -> None:
        """The direct-execution fallback is a completion path too."""
        gateway = MagicMock()
        gateway.execute_approved.return_value = {"ok": True}
        self.store["a-1"] = _approval_action(owner="tenant-a")
        memory, memory_store = _memory()
        out = self._service(
            gateway, graph=False, memory_service=memory,
        ).approve(AgentApproveRequest(action_id="a-1", approved=True, session_id="sess-1"))
        self.assertEqual(out["status"], "completed")
        self.assertEqual([record["owner"] for record in memory_store.added], ["tenant-a"])

    def test_an_unowned_action_cannot_spend_a_grant(self) -> None:
        gateway = MagicMock()
        action = _approval_action()
        del action["owner"]
        self.store["a-1"] = action
        with self.assertRaisesRegex(AuthorizationError, "verified owner"):
            self._service(gateway).approve(AgentApproveRequest(
                action_id="a-1", approved=True, session_id="sess-1",
            ))
        self.assertEqual(self.store["a-1"], action)
        gateway.execute_approved.assert_not_called()


class UIActionServiceTests(_ServiceFixture):
    """Desktop ack processing, multi-step chaining, and finalisation."""

    def _service(self, **over) -> UIActionService:
        return UIActionService(
            llm_runtime=_llm(), pending_actions=self.store, pending_lock=self.lock,
            tool_gateway=over.pop("tool_gateway", None),
            tool_registry=over.pop("tool_registry", None),
            **over,
        )

    def test_shared_wiring_properties_surface_the_injected_objects(self) -> None:
        llm, gateway, registry = _llm(), MagicMock(), MagicMock()
        svc = UIActionService(
            llm_runtime=llm, pending_actions=self.store, pending_lock=self.lock,
            tool_gateway=gateway, tool_registry=registry,
        )
        self.assertIs(svc.llm_runtime, llm)
        self.assertIs(svc.pending_actions, self.store)
        self.assertIs(svc.pending_lock, self.lock)
        self.assertIs(svc.tool_gateway, gateway)
        self.assertIs(svc.tool_registry, registry)

    def test_unknown_request_raises_not_found(self) -> None:
        with self.assertRaises(NotFoundError):
            self._service().ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="ghost", success=True)
            )

    def test_blank_owner_cannot_resume_a_desktop_run(self) -> None:
        for invalid in (None, 17, "", " "):
            action = _ui_action(owner=invalid)
            self.store["r-1"] = action
            with self.assertRaisesRegex(AuthorizationError, "verified owner"):
                self._service().ui_action_result(
                    AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
                )
            self.assertEqual(self.store["r-1"], action)

    def test_request_without_ui_ack_is_rejected(self) -> None:
        self.store["r-1"] = _ui_action(ui_ack=False)
        with self.assertRaises(NotFoundError):
            self._service().ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
            )

    def test_an_ack_from_another_session_is_refused_without_spending_it(self) -> None:
        """The request id is a capability for *this* session's run (ADR 0047).

        ``approve`` already refuses an action from another session; the desktop
        ack accepted the id alone, so a queued or stale ack from another window
        could resume the wrong run. A mismatch must also leave the parked
        action in place: refusing to answer for a session may not destroy the
        capability the owning session still needs.
        """
        self.store["r-1"] = _ui_action()
        with self.assertRaises(AuthorizationError):
            self._service().ui_action_result(
                AgentUiActionResultRequest(session_id="sess-other", request_id="r-1", success=True)
            )
        # An omitted session id is a mismatch, never a pass.
        with self.assertRaises(AuthorizationError):
            self._service().ui_action_result(
                AgentUiActionResultRequest(request_id="r-1", success=True)
            )
        self.assertIn("r-1", self.store)
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        self.assertEqual(out["status"], "completed")

    def test_successful_finalise_without_messages_reports_completed(self) -> None:
        self.store["r-1"] = _ui_action(messages=[])
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True, result={"detail": "ok"})
        )
        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["session_id"], "sess-2")
        self.assertEqual(out["prior_step_count"], 1)
        final = out["steps"][-1]
        self.assertEqual(final["type"], "final_answer")
        self.assertIn(VALID_ACTION, final["content"])

    def test_failed_finalise_reports_failed(self) -> None:
        self.store["r-1"] = _ui_action()
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=False)
        )
        self.assertEqual(out["status"], "failed")
        self.assertIn("Không thể thực thi", out["steps"][-1]["content"])

    def test_finalise_propagates_stored_retry_index(self) -> None:
        self.store["r-1"] = _ui_action(retry_message_index=7)
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        self.assertEqual(out["retry_message_index"], 7)

    def test_chaining_queues_the_next_desktop_action(self) -> None:
        self.store["r-1"] = _ui_action(
            next_actions=[{"action": "admin.logout"}, {"action": "admin.login"}],
        )
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        self.assertEqual(out["status"], "pending_ui_action")
        next_id = out["request_id"]
        self.assertNotEqual(next_id, "r-1")
        self.assertEqual(out["ui_action"]["action"], "admin.logout")
        # The remainder of the plan is carried onto the queued entry.
        self.assertEqual(self.store[next_id]["next_actions"], [{"action": "admin.login"}])
        self.assertEqual(self.store[next_id]["iteration"], 2)
        self.assertTrue(self.store[next_id]["ui_ack"])
        self.assertEqual(out["steps"][-1]["type"], "tool_call")

    def test_chaining_carries_the_owner_onto_the_queued_action(self) -> None:
        """A multi-step desktop workflow may be acknowledged in several
        requests; the tenant must follow the plan, not reset to the default."""
        self.store["r-1"] = _ui_action(
            owner="tenant-a",
            next_actions=[{"action": "admin.logout"}, {"action": "admin.login"}],
        )
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        next_id = out["request_id"]
        self.assertEqual(self.store[next_id]["owner"], "tenant-a")

    def test_desktop_ack_resume_consolidates_under_the_parked_owner(self) -> None:
        self.store["r-1"] = _ui_action(
            owner="tenant-a", messages=[{"role": "system", "content": "be brief"}],
        )
        memory, memory_store = _memory()
        with patch.object(agents_context, "run_langgraph_agent", return_value={
            "status": "completed",
            "steps": [{"type": "final_answer", "content": "done"}],
        }) as runner:
            out = self._service(memory_service=memory).ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
            )
        self.assertEqual(out["status"], "completed")
        self.assertEqual(runner.call_args.kwargs["owner"], "tenant-a")
        self.assertEqual([record["owner"] for record in memory_store.added], ["tenant-a"])

    def test_a_finalised_ack_without_a_resume_is_still_remembered(self) -> None:
        """The plain-text finalisation is a completion path too."""
        self.store["r-1"] = _ui_action(owner="tenant-a", messages=[])
        memory, memory_store = _memory()
        out = self._service(memory_service=memory).ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
        )
        self.assertEqual(out["status"], "completed")
        self.assertEqual([record["owner"] for record in memory_store.added], ["tenant-a"])

    def test_a_failed_ack_is_never_remembered(self) -> None:
        self.store["r-1"] = _ui_action(owner="tenant-a", messages=[])
        memory, memory_store = _memory()
        out = self._service(memory_service=memory).ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=False)
        )
        self.assertEqual(out["status"], "failed")
        self.assertEqual(memory_store.added, [])

    def test_chaining_rejects_a_non_dict_entry(self) -> None:
        self.store["r-1"] = _ui_action(next_actions=["admin.logout"])
        with self.assertRaises(UnprocessableRequestError):
            self._service().ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
            )

    def test_chaining_rejects_an_unsupported_action(self) -> None:
        self.store["r-1"] = _ui_action(next_actions=[{"action": "not.a.real.action"}])
        with self.assertRaises(UnprocessableRequestError):
            self._service().ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
            )

    def test_failed_result_does_not_chain(self) -> None:
        self.store["r-1"] = _ui_action(next_actions=[{"action": "admin.logout"}])
        out = self._service().ui_action_result(
            AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=False)
        )
        # A failure ends the workflow instead of queueing the next step.
        self.assertEqual(out["status"], "failed")
        self.assertEqual(len(self.store), 0)

    def test_resume_fork_hands_the_runner_its_ui_context(self) -> None:
        self.store["r-1"] = _ui_action(messages=[{"role": "system", "content": "be brief"}])
        with patch.object(agents_context, "run_langgraph_agent", return_value={"status": "completed"}) as runner:
            self._service().ui_action_result(
                AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True)
            )
        kwargs = runner.call_args.kwargs
        self.assertEqual(kwargs["system_prompt"], "be brief")
        self.assertTrue(kwargs["resume_with_reflection"])
        # Resume keeps the real validator (review 27); only the id is a no-op.
        self.assertIs(kwargs["generate_action_id_fn"], agents_context.RESUME_ACTION_ID)
        # The desktop ack is injected into the resumed history for the graph.
        self.assertEqual(kwargs["initial_messages"][-2]["role"], "assistant")
        self.assertEqual(kwargs["initial_messages"][-1]["role"], "user")

    def test_finalise_without_langgraph_availability_reports_completed(self) -> None:
        """A missing graph class falls back to plain text."""
        from ai_assistant.agents.context import AgentRunContext

        self.store["r-1"] = _ui_action(messages=[{"role": "user", "content": "hi"}])
        svc = self._service()
        # Swap in a context whose graph class is absent so the resume branch
        # is skipped.
        svc._ctx = AgentRunContext(
            llm_runtime=svc.llm_runtime, pending_actions=self.store,
            pending_lock=self.lock, local_agent_graph=None,
        )
        out = svc.ui_action_result(AgentUiActionResultRequest(session_id="sess-2", request_id="r-1", success=True))
        self.assertEqual(out["status"], "completed")


if __name__ == "__main__":
    unittest.main()

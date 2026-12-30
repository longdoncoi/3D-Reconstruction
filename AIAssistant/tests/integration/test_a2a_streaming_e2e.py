"""End-to-end integration tests for A2A streaming and task lifecycle.

Covers the full A2A 0.3 flow: task submission, status polling, streaming
subscription, cancellation, and approval resume.
"""
from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_assistant.adapters.a2a_router import build_a2a_router
from ai_assistant.adapters.http.security import TransportPolicy
from ai_assistant.application.tasks import TaskService
from ai_assistant.domain.tasks import AgentTask, TaskStatus


class _MockTaskStore:
    """In-memory task store for testing."""

    def __init__(self) -> None:
        self._tasks: dict[str, AgentTask] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        # Cursors the service was asked for — proves the router resumes from a
        # cursor instead of re-reading and re-slicing the whole log each poll.
        self.event_reads: list[tuple[str, int]] = []

    def commit(self, task: AgentTask, *, expected: TaskStatus | None = None,
               events: tuple[tuple[str, dict[str, Any]], ...] = ()) -> bool:
        """ADR 0032: the port's single unit of work — state and events land
        together, and a refused compare-and-set writes neither."""
        with self._lock:
            if expected is not None:
                current = self._tasks.get(task.id)
                if current is None or current.status != expected:
                    return False
            self._tasks[task.id] = task
            recorded = self._events.setdefault(task.id, [])
            for kind, data in events:
                # Round-trip through JSON like the SQLite store does, so domain
                # enums arrive in the SSE stream as their string form.
                payload = json.loads(json.dumps(data, default=str))
                recorded.append({"seq": len(recorded) + 1, "kind": kind, "data": payload})
            return True

    def get(self, task_id: str) -> AgentTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def append_event(self, task_id: str, kind: str, data: dict) -> None:
        with self._lock:
            recorded = self._events.get(task_id)
            if recorded is not None:
                # Round-trip through JSON like the SQLite store does, so domain
                # enums arrive in the SSE stream as their string form.
                payload = json.loads(json.dumps(data, default=str))
                recorded.append({"seq": len(recorded) + 1, "kind": kind, "data": payload})

    def events(self, task_id: str, *, since: int = 0) -> list[dict[str, Any]]:
        """Cursor form of the port: ``since`` is a store-native ordering key.

        Events carry the 1-based ``seq`` the SQLite store exposes, so the router
        resumes from a cursor instead of re-reading and re-slicing the log.
        """
        with self._lock:
            recorded = self._events.get(task_id, [])
            self.event_reads.append((task_id, since))
            return [event for event in recorded if event["seq"] > since]

    def list(self, *, context_id: str | None = None, limit: int = 100,
             owner: str | None = None) -> list[AgentTask]:
        with self._lock:
            tasks = list(self._tasks.values())
            if context_id:
                tasks = [t for t in tasks if t.context_id == context_id]
            if owner is not None:
                tasks = [t for t in tasks if t.owner == owner]
            return tasks[:limit]


class A2AStreamingE2ETests(unittest.TestCase):
    """End-to-end A2A streaming and lifecycle tests."""

    def setUp(self) -> None:
        self.store = _MockTaskStore()
        self.service = TaskService(
            self.store,
            MagicMock(return_value={"status": "completed", "content": "Done", "steps": []}),
            frozenset({"supervisor", "research"}),
        )
        self.router = build_a2a_router(
            self.service, "Test Agent", "1.0.0",
            policy=TransportPolicy(a2a_token="test-token"),
        )
        self.app = FastAPI()
        self.app.include_router(self.router)
        self.client = TestClient(
            self.app, client=("127.0.0.1", 50000),
            headers={"Authorization": "Bearer test-token"},
        )

    def test_submit_task_returns_task_payload(self) -> None:
        """POST /message:send returns a valid A2A task payload."""
        response = self.client.post(
            "/message:send",
            json={
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{"kind": "text", "text": "Hello"}],
                },
                "configuration": {"returnImmediately": True},
            },
            headers={"A2A-Version": "0.3"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("task", data)
        self.assertEqual(data["task"]["status"]["state"], "submitted")
        self.assertIn("id", data["task"])

    def test_get_task_by_id(self) -> None:
        """GET /tasks/{id} returns the task."""
        # Submit a task
        submit_resp = self.client.post(
            "/message:send",
            json={
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{"kind": "text", "text": "Hello"}],
                },
            },
            headers={"A2A-Version": "0.3"},
        )
        task_id = submit_resp.json()["task"]["id"]

        # Get the task
        get_resp = self.client.get(f"/tasks/{task_id}", headers={"A2A-Version": "0.3"})
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["task"]["id"], task_id)

    def test_list_tasks(self) -> None:
        """GET /tasks returns a list of tasks."""
        # Submit two tasks
        for i in range(2):
            self.client.post(
                "/message:send",
                json={
                    "message": {
                        "role": "ROLE_USER",
                        "parts": [{"kind": "text", "text": f"Task {i}"}],
                    },
                },
                headers={"A2A-Version": "0.3"},
            )

        # List tasks
        list_resp = self.client.get("/tasks", headers={"A2A-Version": "0.3"})
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(len(list_resp.json()["tasks"]), 2)

    def test_cancel_task(self) -> None:
        """POST /tasks/{id}:cancel cancels a running task."""
        # Use a slow executor to ensure the task is still running when we cancel
        self.service._executor = MagicMock(side_effect=lambda task: (time.sleep(0.5), {"status": "completed", "content": "Done", "steps": []})[1])

        # Submit a task
        submit_resp = self.client.post(
            "/message:send",
            json={
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{"kind": "text", "text": "Long task"}],
                },
            },
            headers={"A2A-Version": "0.3"},
        )
        task_id = submit_resp.json()["task"]["id"]

        # Cancel it while it's still running
        cancel_resp = self.client.post(f"/tasks/{task_id}:cancel", headers={"A2A-Version": "0.3"})
        self.assertEqual(cancel_resp.status_code, 200)
        self.assertEqual(cancel_resp.json()["task"]["status"]["state"], "canceled")

    def test_cancel_nonexistent_task_returns_409(self) -> None:
        """Cancelling a non-existent task returns 409."""
        response = self.client.post("/tasks/nonexistent:cancel", headers={"A2A-Version": "0.3"})
        self.assertEqual(response.status_code, 409)

    def test_get_nonexistent_task_returns_404(self) -> None:
        """Getting a non-existent task returns 404."""
        response = self.client.get("/tasks/nonexistent", headers={"A2A-Version": "0.3"})
        self.assertEqual(response.status_code, 404)

    def test_version_mismatch_returns_400(self) -> None:
        """Sending wrong A2A-Version returns 400."""
        response = self.client.post(
            "/message:send",
            json={
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{"kind": "text", "text": "Hello"}],
                },
            },
            headers={"A2A-Version": "0.2"},
        )
        self.assertEqual(response.status_code, 400)

    def test_agent_card_discovery(self) -> None:
        """GET /.well-known/agent.json returns valid Agent Card."""
        response = self.client.get("/.well-known/agent.json")
        self.assertEqual(response.status_code, 200)
        card = response.json()
        self.assertEqual(card["protocolVersion"], "0.3")
        self.assertIn("skills", card)
        self.assertGreater(len(card["skills"]), 0)

    def test_json_rpc_send_message(self) -> None:
        """JSON-RPC message/send works."""
        response = self.client.post(
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "message/send",
                "params": {
                    "message": {
                        "role": "ROLE_USER",
                        "parts": [{"kind": "text", "text": "Hello via RPC"}],
                    },
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["jsonrpc"], "2.0")
        self.assertEqual(data["id"], 1)
        self.assertIn("result", data)
        self.assertIn("task", data["result"])

    def test_json_rpc_unsupported_method_returns_error(self) -> None:
        """JSON-RPC with unsupported method returns error."""
        response = self.client.post(
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "unsupported/method",
                "params": {},
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("error", data)
        self.assertEqual(data["error"]["code"], -32601)

    def test_subscribe_to_nonexistent_task_returns_404(self) -> None:
        """Subscribing to a non-existent task returns 404."""
        response = self.client.post("/tasks/nonexistent:subscribe", headers={"A2A-Version": "0.3"})
        self.assertEqual(response.status_code, 404)

    def test_resume_nonexistent_task_returns_409(self) -> None:
        """Resuming a non-existent task returns 409."""
        response = self.client.post(
            "/tasks/nonexistent:resume",
            json={"input": {}},
            headers={"A2A-Version": "0.3"},
        )
        self.assertEqual(response.status_code, 409)


    def test_status_subscription_never_reads_or_leaks_the_event_log(self) -> None:
        self.service._executor = MagicMock(
            side_effect=lambda task: (time.sleep(0.4), {"status": "completed", "content": "Done", "steps": []})[1]
        )
        submit_resp = self.client.post(
            "/message:send",
            json={"message": {"role": "ROLE_USER", "parts": [{"kind": "text", "text": "Stream me"}]}},
            headers={"A2A-Version": "0.3"},
        )
        task_id = submit_resp.json()["task"]["id"]
        self.store.append_event(task_id, "message", {"text": "step-1"})

        with self.client.stream("POST", f"/tasks/{task_id}:subscribe") as stream:
            self.assertEqual(stream.status_code, 200)
            body = "".join(stream.iter_text())

        self.assertIn('"task"', body)
        self.assertIn('"completed"', body)
        self.assertNotIn("step-1", body)
        self.assertEqual(self.store.event_reads, [])


class A2ARestartTests(unittest.TestCase):
    def test_a_parked_task_survives_cutover_and_only_its_owner_can_resume(self):
        from tempfile import TemporaryDirectory

        from ai_assistant.adapters.persistence.sqlite_store import SqliteTaskStore
        from ai_assistant.adapters.persistence.storage_crypto import AesGcmFieldCipher
        from scripts.upgrade_state import upgrade_database

        with TemporaryDirectory() as temp:
            original = Path(temp) / "tasks.sqlite"
            target = Path(temp) / "Cache" / "tasks.sqlite"
            target.parent.mkdir()
            cipher = AesGcmFieldCipher(b"k" * 32)
            headers = {"A2A-Version": "0.3", "Authorization": "Bearer alpha-token"}
            intruder = {**headers, "Authorization": "Bearer beta-token"}
            policy = TransportPolicy(a2a_tenants={"alpha-token": "alpha", "beta-token": "beta"})

            def peer(db_path, execute):
                store = SqliteTaskStore(db_path, cipher=cipher)
                service = TaskService(store, execute, frozenset({"supervisor"}))
                app = FastAPI()
                app.include_router(build_a2a_router(service, "assistant", "3.0", policy=policy))
                return service, TestClient(app, client=("127.0.0.1", 50000), headers=headers)

            def wait(client, path, state):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    task = client.get(path).json()["task"]
                    if task["status"]["state"] == state:
                        return task
                    time.sleep(0.02)
                self.fail(f"Task did not reach {state}")

            def park(_task):
                return {"status": "input_required", "continuation": {"step": 3}}

            service, first = peer(original, park)
            try:
                with first:
                    sent = first.post("/message:send", json={
                        "capability": "supervisor",
                        "message": {"role": "ROLE_USER", "contextId": "thread-19",
                                    "parts": [{"kind": "text", "text": "continue"}]},
                    })
                    self.assertEqual(sent.status_code, 200, sent.text)
                    path = "/tasks/" + sent.json()["task"]["id"]
                    waiting = wait(first, path, "input-required")
                    self.assertEqual(waiting["contextId"], "thread-19")
                    self.assertNotIn("continuation", json.dumps(waiting))
            finally:
                self.assertTrue(service.close())

            self.assertTrue(upgrade_database(original, target, "apply"))
            self.assertFalse(upgrade_database(original, target, "apply"))
            seen = []

            def finish(task):
                seen.append((task.owner, task.metadata["agent_run.continuation"], task.metadata["agent_run.resume"]))
                return {"status": "completed", "content": "confirmed"}

            resumed, second = peer(target, finish)
            try:
                with second:
                    self.assertEqual(second.get(path, headers=intruder).status_code, 404)
                    body = {"input": {"answer": "yes"}}
                    self.assertEqual(second.post(path + ":resume", headers=intruder, json=body).status_code, 409)
                    self.assertEqual(second.post(path + ":resume", json=body).status_code, 200)
                    done = wait(second, path, "completed")
                    self.assertEqual(done["contextId"], "thread-19")
                    self.assertEqual(done["artifacts"][0]["parts"][0]["data"]["content"], "confirmed")
                    self.assertEqual(second.post(path + ":resume", json=body).status_code, 409)
                    self.assertEqual(seen, [("alpha", {"step": 3}, body["input"])])
            finally:
                self.assertTrue(resumed.close())
            with self.assertRaisesRegex(ValueError, "destination changed"):
                upgrade_database(original, target, "rollback")


if __name__ == "__main__":
    unittest.main()

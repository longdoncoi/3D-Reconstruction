"""Exercise A2A HTTP, status subscriptions and JSON-RPC through FastAPI."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_assistant.adapters import a2a_protocol
from ai_assistant.adapters.a2a_client import TrustedA2AClient
from ai_assistant.adapters.a2a_protocol import A2ARouter, RemoteAgent
from ai_assistant.adapters.a2a_router import _task_snapshots, build_a2a_router
from ai_assistant.adapters.http.security import TransportPolicy
from ai_assistant.domain.errors import TaskCapacityError
from ai_assistant.domain.security import DataClassification
from ai_assistant.domain.tasks import AgentTask, TaskStatus

_COMPLETE = TaskStatus.COMPLETED


def _task(task_id: str, *, status: TaskStatus = _COMPLETE,
          context_id: str | None = None) -> AgentTask:
    return AgentTask(
        id=task_id,
        capability="supervisor",
        message="hello",
        context_id=context_id,
        metadata={},
        classification=DataClassification.INTERNAL,
        status=status,
    )


def _state(payload: dict) -> str:
    """``task_payload`` nests the state under ``status.state`` (A2A 0.3)."""
    return payload["status"]["state"]


class _FakeService:
    """Duck-typed ``TaskService`` over an in-memory dict.

    ``cancellable``/``resumable`` are switches so the 409 branches are
    reachable without a second implementation, and ``AgentTask`` is frozen
    (ADR 0010), so state advances by replacement rather than mutation.
    """

    def __init__(self) -> None:
        self.store: dict[str, AgentTask] = {}
        self.submitted: list[tuple] = []
        self.list_limits: list[int] = []
        self.capabilities = frozenset({"supervisor", "code"})
        self.cancellable = True
        self.resumable = True
        self.at_capacity = False
        self.on_poll = None  # optional per-poll hook, used by the SSE tests

    def add(self, task: AgentTask) -> AgentTask:
        self.store[task.id] = task
        return task

    def submit(self, capability, message, metadata=None, context_id=None, classification=None,
               *, owner="default"):
        self.submitted.append((capability, message, context_id))
        task = replace(_task(f"t-{len(self.submitted)}", context_id=context_id),
                       status=TaskStatus.SUBMITTED, owner=owner)
        self.store[task.id] = task
        return task

    def get(self, task_id, *, owner="default"):
        if self.on_poll is not None:
            self.on_poll()
        task = self.store.get(task_id)
        if task is None or task.owner != owner:
            return None
        return task

    def list(self, *, context_id=None, limit=100, owner="default"):
        self.list_limits.append(limit)
        tasks = [
            task for task in self.store.values()
            if task.owner == owner and (context_id is None or task.context_id == context_id)
        ]
        return tuple(tasks[:limit])

    def cancel(self, task_id, *, owner="default"):
        task = self.get(task_id, owner=owner)
        if task is None or not self.cancellable:
            return None
        self.store[task_id] = replace(task, status=TaskStatus.CANCELED)
        return self.store[task_id]

    def resume(self, task_id, input_data, *, owner="default"):
        if self.at_capacity:
            raise TaskCapacityError(1)
        task = self.get(task_id, owner=owner)
        if task is None or not self.resumable:
            return None
        self.store[task_id] = replace(task, status=TaskStatus.WORKING)
        return self.store[task_id]


def _client(service: _FakeService, policy=None, max_subscribers=None,
            card_base_url: str | None = None) -> TestClient:
    """Build the app and call it as a loopback peer.

    The A2A surface is loopback-only until remote access is opted into with a
    token (ADR 0008), so the client must present a loopback address —
    Starlette's default ``testclient`` peer is refused with a 403 before any
    route handler would run.
    """
    app = FastAPI()
    use_default_token = policy is None
    resolved_policy = policy or TransportPolicy(a2a_token="test-token")
    kwargs = {"policy": resolved_policy, "max_subscribers": max_subscribers}
    if card_base_url is not None:
        kwargs["card_base_url"] = card_base_url
    app.include_router(build_a2a_router(service, "assistant", "3.0", **kwargs))
    headers = (
        {"Authorization": f"Bearer {resolved_policy.a2a_token}"}
        if use_default_token else None
    )
    return TestClient(
        app, client=("127.0.0.1", 50000), headers=headers,
        raise_server_exceptions=False,
    )


class AuthenticatedPeerIntegrationTests(unittest.TestCase):
    """An outbound client can discover and call a token-gated peer router."""

    def test_two_instances_share_the_authenticated_a2a_contract(self) -> None:
        endpoint = "http://peer.example"
        service = _FakeService()
        peer = _client(
            service,
            policy=TransportPolicy(a2a_token="shared-peer-token"),
            card_base_url=endpoint,
        )

        class _Response:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self, amount: int = -1) -> bytes:
                return self._body if amount < 0 else self._body[:amount]

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

        def _bridge(request, timeout=0.0):
            del timeout
            parsed = urlsplit(request.full_url)
            target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            response = peer.request(
                request.get_method(),
                target,
                headers=dict(request.header_items()),
                content=request.data,
            )
            self.assertLess(response.status_code, 400, response.text)
            return _Response(response.content)

        client = TrustedA2AClient(
            trusted_endpoints=frozenset({endpoint}),
            bearer_token="shared-peer-token",
            # TestClient is an in-process HTTP bridge with no TLS socket. The
            # explicit development override keeps this contract test honest;
            # production remains HTTPS-only by default.
            allow_insecure_http=True,
        )
        with patch("ai_assistant.adapters.a2a_client.urlopen", side_effect=_bridge):
            cards = client.discover()
            outcome = client.submit(endpoint, "supervisor", "hello", context_id="conversation-42")

        self.assertEqual(cards[endpoint].name, "assistant")
        self.assertEqual(outcome["routing"], "remote_selected")
        self.assertEqual(outcome["task"]["status"]["state"], "submitted")
        self.assertEqual(outcome["task"]["contextId"], "conversation-42")
        self.assertEqual(service.submitted, [("supervisor", "hello", "conversation-42")])
        headers = {"Authorization": "Bearer shared-peer-token"}
        task_id = outcome["task"]["id"]
        self.assertEqual(peer.get(f"/tasks/{task_id}").status_code, 401)
        self.assertEqual(peer.get("/tasks?contextId=other", headers=headers).json()["tasks"], [])
        task = service.store[task_id]
        service.store[task_id] = replace(task, status=_COMPLETE, result={"content": "answer"})
        completed = peer.get(f"/tasks/{task_id}", headers=headers).json()["task"]
        self.assertEqual(completed["contextId"], "conversation-42")
        self.assertEqual(completed["status"]["state"], "completed")
        self.assertEqual(completed["artifacts"][0]["parts"][0]["data"]["content"], "answer")


def _send_body(text: str, *, task_id: str | None = None,
               message_context_id: str | None = None, **extra) -> dict:
    """Build a message with its task and conversation identifiers."""
    message: dict = {"role": "ROLE_USER", "parts": [{"kind": "text", "text": text}]}
    if task_id is not None:
        message["taskId"] = task_id
    if message_context_id is not None:
        message["contextId"] = message_context_id
    body: dict = {"message": message, "capability": "supervisor"}
    body.update(extra)
    return body


class AgentCardAndSendRoutesTests(unittest.TestCase):
    def test_agent_card_advertises_the_endpoint_and_capabilities(self):
        with _client(_FakeService()) as client:
            card = client.get("/.well-known/agent.json").json()
        self.assertEqual(card["url"], "http://127.0.0.1:8080/a2a")
        self.assertEqual(card["name"], "assistant")
        self.assertEqual(card["version"], "3.0")
        self.assertEqual(card["protocolVersion"], "0.3")
        self.assertEqual(sorted(s["id"] for s in card["skills"]), ["code", "supervisor"])

    def test_the_advertised_url_is_the_configured_one(self):
        """ADR 0032: the card publishes the *configured* base URL."""
        with _client(_FakeService(), card_base_url="https://ai.internal:8443/") as client:
            card = client.get("/.well-known/agent.json").json()
        self.assertEqual(card["url"], "https://ai.internal:8443/a2a")
        self.assertEqual(
            card["supportedInterfaces"][0]["url"], "https://ai.internal:8443"
        )

    def test_a_spoofed_host_header_cannot_rewrite_the_advertised_url(self):
        """ADR 0032: the card used to be built from ``request.base_url``, which
        is derived from the Host header. A peer sending ``Host: evil.example``
        made this server publish a card pointing at the attacker — and a peer
        that trusts the card dispatches its tasks there."""
        with _client(_FakeService(), card_base_url="https://ai.internal:8443") as client:
            card = client.get(
                "/.well-known/agent.json", headers={"Host": "evil.example"}
            ).json()
        self.assertEqual(card["url"], "https://ai.internal:8443/a2a")
        self.assertNotIn("evil.example", json.dumps(card))

    def test_message_send_submits_and_returns_the_task(self):
        service = _FakeService()
        with _client(service) as client:
            response = client.post("/message:send", json=_send_body("xin chào"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(_state(response.json()["task"]), "submitted")
        self.assertEqual(service.submitted[0][1], "xin chào")

    def test_message_send_joins_multiple_text_parts(self):
        service = _FakeService()
        body = _send_body("part one")
        body["message"]["parts"].append({"kind": "text", "text": "part two"})
        with _client(service) as client:
            client.post("/message:send", json=body)
        self.assertEqual(service.submitted[0][1], "part one\npart two")

    def test_old_routes_and_import_are_removed(self):
        self.assertIsNone(importlib.util.find_spec("ai_assistant.adapters.a2a"))
        service = _FakeService()
        service.add(_task("t1"))
        with _client(service) as client:
            for method, path in (("POST", "/send"), ("GET", ""), ("GET", "/t1"),
                                 ("POST", "/t1:cancel"), ("POST", "/t1:resume"), ("GET", "/t1/events")):
                with self.subTest(path=path):
                    response = client.request(method, "/a2a/tasks" + path, json=_send_body("old"))
                    self.assertEqual(response.status_code, 404)
        self.assertEqual(service.submitted, [])

    def test_misplaced_context_is_rejected_before_admission(self):
        service = _FakeService()
        with _client(service) as client:
            for body in (_send_body("old", context_id="a"), _send_body("old", contextId="a"),
                         {"message": {"parts": [{"text": "old"}], "context_id": "a"}}):
                self.assertEqual(client.post("/message:send", json=body).status_code, 422)
            self.assertEqual(client.get("/tasks?context_id=old").status_code, 422)
        self.assertEqual(service.submitted, [])


class VersionGuardTests(unittest.TestCase):
    def test_wrong_version_is_rejected_with_the_supported_list(self):
        with _client(_FakeService()) as client:
            response = client.get("/tasks/t1", headers={"A2A-Version": "0.2"})
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertEqual(detail["supportedVersions"], ["0.3"])
        self.assertIn("version-not-supported", detail["type"])

    def test_absent_header_is_accepted(self):
        service = _FakeService()
        service.add(_task("t1"))
        with _client(service) as client:
            self.assertEqual(client.get("/tasks/t1").status_code, 200)

    def test_declared_version_is_accepted(self):
        service = _FakeService()
        service.add(_task("t1"))
        with _client(service) as client:
            response = client.get("/tasks/t1", headers={"A2A-Version": "0.3"})
        self.assertEqual(response.status_code, 200)


class StandardTaskRouteTests(unittest.TestCase):
    def test_get_task_round_trips(self):
        service = _FakeService()
        service.add(_task("t1"))
        with _client(service) as client:
            self.assertEqual(client.get("/tasks/t1").json()["task"]["id"], "t1")

    def test_get_unknown_task_is_404(self):
        with _client(_FakeService()) as client:
            self.assertEqual(client.get("/tasks/missing").status_code, 404)

    def test_list_tasks_filters_by_context(self):
        service = _FakeService()
        service.add(_task("a", context_id="ctx-a"))
        service.add(_task("b", context_id="ctx-b"))
        with _client(service) as client:
            listed = client.get("/tasks", params={"contextId": "ctx-a"}).json()["tasks"]
        self.assertEqual([t["id"] for t in listed], ["a"])

    def test_list_tasks_honours_the_limit(self):
        service = _FakeService()
        service.add(_task("a"))
        service.add(_task("b"))
        with _client(service) as client:
            self.assertEqual(len(client.get("/tasks", params={"limit": 1}).json()["tasks"]), 1)

    def test_cancel_task(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.WORKING))
        with _client(service) as client:
            cancelled = client.post("/tasks/t1:cancel").json()["task"]
        self.assertEqual(_state(cancelled), "canceled")

    def test_cancel_refuses_a_task_that_cannot_be_cancelled(self):
        service = _FakeService()
        service.add(_task("t1"))
        service.cancellable = False
        with _client(service) as client:
            response = client.post("/tasks/t1:cancel")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "A2A task cannot be cancelled")

    def test_resume_task(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.INPUT_REQUIRED))
        with _client(service) as client:
            resumed = client.post("/tasks/t1:resume", json={"input": {"answer": "yes"}}).json()["task"]
        self.assertEqual(_state(resumed), "working")

    def test_resume_refuses_a_task_that_cannot_be_resumed(self):
        service = _FakeService()
        service.add(_task("t1"))
        service.resumable = False
        with _client(service) as client:
            response = client.post("/tasks/t1:resume", json={"input": {}})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "A2A task cannot be resumed")


class SubscribeStreamTests(unittest.TestCase):
    def test_subscribe_unknown_task_is_404(self):
        with _client(_FakeService()) as client:
            self.assertEqual(client.post("/tasks/missing:subscribe").status_code, 404)

    @staticmethod
    def _script(service: _FakeService, statuses: list[TaskStatus]) -> None:
        """Allow for the initial admission check before the status polls."""
        remaining = [service.store["t1"].status, *statuses]
        service.on_poll = lambda: service.store.__setitem__(
            "t1",
            replace(service.store["t1"], status=remaining.pop(0) if remaining else _COMPLETE),
        )

    def test_subscribe_emits_the_snapshot_then_status_updates(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.WORKING))
        # Poll 1 snapshots, poll 2 reports the terminal state and ends the stream.
        self._script(service, [TaskStatus.WORKING, _COMPLETE])

        with _client(service) as client:
            body = client.post("/tasks/t1:subscribe").text

        first, second = body.split("\n\n")[:2]
        self.assertIn('"task"', first)
        self.assertIn('"statusUpdate"', second)
        self.assertIn('"completed"', second)

    def test_subscribe_stays_silent_when_the_status_is_unchanged(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.WORKING))
        # Poll 2 repeats the status (no frame); poll 3 finishes the stream.
        self._script(service, [TaskStatus.WORKING, TaskStatus.WORKING, _COMPLETE])

        with _client(service) as client:
            body = client.post("/tasks/t1:subscribe").text

        # Two frames despite three polls: the unchanged one was suppressed.
        self.assertEqual(body.count("data:"), 2)
        self.assertEqual(body.count('"task"'), 1)


class DispatchClassificationTests(unittest.TestCase):
    """The production delegation shape must survive the egress classifier."""

    def test_session_and_idempotency_keys_stay_internal(self) -> None:
        from types import SimpleNamespace

        client = MagicMock()
        client.submit.return_value = {"routing": "remote_selected"}
        router = A2ARouter(client=client)
        payload = {
            "tool": "read_file",
            "parameters": {"path": "notes.txt"},
            "session_id": "s1",
            "idempotency_key": "k1",
        }
        router._dispatch(
            SimpleNamespace(url="https://peer.example"), "research", "read notes", payload,
        )
        kwargs = client.submit.call_args.kwargs
        self.assertEqual(kwargs["classification"], DataClassification.INTERNAL)
        self.assertEqual(kwargs["metadata"], payload)


class SubscribeDeadlineTests(unittest.TestCase):
    """A non-terminal task must not keep a subscriber forever."""

    def test_the_deadline_ends_a_stream_that_never_reaches_a_terminal_state(self) -> None:
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.WORKING))

        async def collect() -> list[AgentTask]:
            return [task async for task in _task_snapshots(service, "t1", owner="default", deadline_seconds=0.0)]

        pages = asyncio.run(collect())
        self.assertEqual([page.status for page in pages], [TaskStatus.WORKING])

    def test_a_vanished_task_stops_the_stream(self) -> None:
        service = _FakeService()

        async def collect() -> list[AgentTask]:
            return [task async for task in _task_snapshots(service, "missing", owner="default")]

        self.assertEqual(asyncio.run(collect()), [])


class SubscriberAdmissionTests(unittest.TestCase):
    """A flood of open streams is refused before it exhausts the worker."""

    def test_the_limiter_counts_and_releases_slots(self) -> None:
        from ai_assistant.adapters.a2a_router import _SubscriberLimiter

        limiter = _SubscriberLimiter(1)
        self.assertTrue(limiter.try_acquire())
        self.assertFalse(limiter.try_acquire())
        self.assertEqual(limiter.active, 1)
        limiter.release()
        self.assertEqual(limiter.active, 0)
        limiter.release()  # an extra close must not underflow

    def test_the_cap_refuses_extra_streams_and_releases_on_completion(self) -> None:
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.WORKING))

        app = FastAPI()
        router = build_a2a_router(
            service, "assistant", "3.0", max_subscribers=1,
            policy=TransportPolicy(a2a_token="test-token"),
        )
        app.include_router(router)
        limiter = getattr(router, "_subscriber_limiter")

        with TestClient(
            app, client=("127.0.0.1", 50000),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            self.assertTrue(limiter.try_acquire())
            standard = client.post("/tasks/t1:subscribe", headers={"A2A-Version": "0.3"})
            self.assertEqual(standard.status_code, 503)
            self.assertEqual(standard.headers["retry-after"], "5")

            limiter.release()
            service.store["t1"] = replace(service.store["t1"], status=_COMPLETE)
            finished = client.post("/tasks/t1:subscribe")
            self.assertEqual(finished.status_code, 200)
            self.assertEqual(limiter.active, 0)


class ResumeCapacityTests(unittest.TestCase):
    def test_resume_at_capacity_is_429_with_retry_after(self):
        """A parked task is resumable; capacity is a different answer (ADR 0041)."""
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.INPUT_REQUIRED))
        service.at_capacity = True
        with _client(service) as client:
            response = client.post("/tasks/t1:resume", json={"input": {}})
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "1")
        self.assertIn("capacity", response.json()["detail"])


class SubmitMessageGuardTests(unittest.TestCase):
    """In-band replies are refused: approvals are out-of-band capabilities."""

    def test_reply_on_an_unknown_task_is_404(self):
        body = _send_body("reply", task_id="missing")
        with _client(_FakeService()) as client:
            self.assertEqual(client.post("/message:send", json=body).status_code, 404)

    def test_reply_with_a_mismatched_context_is_409(self):
        service = _FakeService()
        service.add(_task("t1", context_id="ctx-1"))
        body = _send_body("reply", task_id="t1", message_context_id="ctx-2")
        with _client(service) as client:
            response = client.post("/message:send", json=body)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "Task context does not match message context")

    def test_reply_declares_the_resume_extension(self):
        service = _FakeService()
        service.add(_task("t1", context_id="ctx-1"))
        body = _send_body("reply", task_id="t1", message_context_id="ctx-1")
        with _client(service) as client:
            response = client.post("/message:send", json=body)
        self.assertEqual(response.status_code, 409)
        detail = response.json()["detail"]
        self.assertIn("resume extension", detail["message"])
        self.assertTrue(detail["extension"])


class JsonRpcEnvelopeTests(unittest.TestCase):
    def _post(self, method: str, params: dict, service: _FakeService | None = None):
        with _client(service or _FakeService()) as client:
            return client.post(
                "/a2a", json={"jsonrpc": "2.0", "id": 7, "method": method, "params": params},
            )

    def test_message_send_preserves_context_and_list_filters(self):
        service = _FakeService()
        body = _send_body("hi", message_context_id="c9")
        result = self._post("message/send", body, service).json()["result"]
        self.assertEqual(_state(result["task"]), "submitted")
        self.assertEqual(result["task"]["contextId"], "c9")
        self.assertEqual(service.submitted, [("supervisor", "hi", "c9")])
        other = self._post("tasks/list", {"contextId": "other"}, service)
        self.assertEqual(other.json()["result"]["tasks"], [])
        self.assertEqual(self._post("tasks/list", {"context_id": "c9"}, service).json()["error"]["code"], -32602)

    def test_removed_send_methods_never_submit(self):
        service = _FakeService()
        for method in ("SendMessage", "tasks/send"):
            reply = self._post(method, _send_body("old"), service).json()
            self.assertEqual(reply["error"]["code"], -32601)
        reply = self._post("message/send", _send_body("old", context_id="c9"), service).json()
        self.assertEqual(reply["error"]["code"], -32602)
        self.assertFalse(service.submitted)

    def test_tasks_get(self):
        service = _FakeService()
        service.add(_task("t1"))
        result = self._post("tasks/get", {"id": "t1"}, service).json()["result"]
        self.assertEqual(result["task"]["id"], "t1")

    def test_tasks_get_unknown_becomes_a_json_rpc_error(self):
        error = self._post("tasks/get", {"id": "missing"}).json()["error"]
        self.assertEqual(error["code"], -32602)
        self.assertIn("A2A task not found", error["message"])

    def test_tasks_list(self):
        service = _FakeService()
        service.add(_task("a"))
        service.add(_task("b"))
        result = self._post("tasks/list", {"limit": 1}, service).json()["result"]
        self.assertEqual(len(result["tasks"]), 1)

    def test_tasks_cancel(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.WORKING))
        result = self._post("tasks/cancel", {"id": "t1"}, service).json()["result"]
        self.assertEqual(_state(result["task"]), "canceled")

    def test_tasks_cancel_refusal_is_a_json_rpc_error(self):
        service = _FakeService()
        service.add(_task("t1"))
        service.cancellable = False
        error = self._post("tasks/cancel", {"id": "t1"}, service).json()["error"]
        self.assertIn("cannot be cancelled", error["message"])

    def test_tasks_resume(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.INPUT_REQUIRED))
        result = self._post("tasks/resume", {"id": "t1", "input": {"a": 1}}, service).json()["result"]
        self.assertEqual(_state(result["task"]), "working")

    def test_tasks_resume_refusal_is_a_json_rpc_error(self):
        service = _FakeService()
        service.add(_task("t1"))
        service.resumable = False
        error = self._post("tasks/resume", {"id": "t1"}, service).json()["error"]
        self.assertIn("cannot be resumed", error["message"])

    def test_tasks_resume_at_capacity_is_a_server_defined_error(self):
        service = _FakeService()
        service.add(_task("t1", status=TaskStatus.INPUT_REQUIRED))
        service.at_capacity = True
        error = self._post("tasks/resume", {"id": "t1"}, service).json()["error"]
        self.assertEqual(error["code"], -32000)
        self.assertIn("capacity", error["message"])

    def test_unknown_method_is_reported_without_failing_the_envelope(self):
        response = self._post("tasks/explode", {})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], 7)
        self.assertIn("Unsupported A2A method", response.json()["error"]["message"])



# ── Protocol router facade (moved from test_coverage_boost4) ───

class A2ARouterFacadeTests(unittest.TestCase):
    """Coverage for the A2ARouter facade."""

    class _FakeClient:
        def __init__(self, outcome) -> None:
            self.outcome = outcome

        def submit(self, *args, **kwargs):
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    def _remote(self) -> RemoteAgent:
        return RemoteAgent(url="https://r.example.com", card={}, skills={"supervisor": {}})

    def _registry(self) -> a2a_protocol.RemoteAgentRegistry:
        registry = a2a_protocol.RemoteAgentRegistry()
        registry._agents["https://r.example.com"] = self._remote()
        return registry

    def test_route_unavailable_when_no_remote(self) -> None:
        result = A2ARouter(registry=a2a_protocol.RemoteAgentRegistry()).route("supervisor", "hi")
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("No trusted remote agent", result["error"])

    def test_route_success(self) -> None:
        client = self._FakeClient({"routing": "remote_selected", "task": {"id": "t1"}})
        result = A2ARouter(client=client, registry=self._registry()).route(
            "supervisor", "hi", {"k": "v"},
        )
        self.assertEqual(result["source"], "remote")
        self.assertEqual(result["task"]["id"], "t1")

    def test_route_rejected_dispatch_becomes_failure(self) -> None:
        client = self._FakeClient({"routing": "rejected_policy", "error": "not allowed"})
        result = A2ARouter(client=client, registry=self._registry()).route("supervisor", "hi")
        self.assertEqual(result["status"], "failed")
        self.assertIn("not allowed", result["error"])

    def test_route_transport_exception_becomes_failure(self) -> None:
        client = self._FakeClient(RuntimeError("socket closed"))
        result = A2ARouter(client=client, registry=self._registry()).route("supervisor", "hi")
        self.assertEqual(result["status"], "failed")
        self.assertIn("socket closed", result["error"])

    def test_find_remote_none_when_skill_absent(self) -> None:
        self.assertIsNone(A2ARouter(registry=self._registry()).find_remote("nonexistent"))

class TaskListLimitClampTests(unittest.TestCase):
    """``limit`` is a caller value: the router clamps it, never trusts it.

    SQLite reads ``LIMIT -1`` as "no limit", so an unclamped parameter would
    hand the whole task table to any loopback caller.
    """

    def _client(self, service: _FakeService) -> TestClient:
        app = FastAPI()
        app.include_router(build_a2a_router(
            service, "assistant", "3.0",
            policy=TransportPolicy(a2a_token="test-token"),
        ))
        return TestClient(
            app, client=("127.0.0.1", 50000),
            headers={"Authorization": "Bearer test-token"},
            raise_server_exceptions=False,
        )

    def test_a_negative_limit_becomes_one_page_entry(self) -> None:
        service = _FakeService()
        service.add(_task("t-1"))
        service.add(_task("t-2"))
        response = self._client(service).get("/tasks", params={"limit": -1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(service.list_limits, [1])
        self.assertEqual(len(response.json()["tasks"]), 1)

    def test_an_oversized_limit_is_capped(self) -> None:
        service = _FakeService()
        service.add(_task("t-1"))
        response = self._client(service).get("/tasks", params={"limit": 100000})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(service.list_limits, [500])

    def test_the_json_rpc_dispatch_clamps_too(self) -> None:
        from ai_assistant.adapters.a2a_router import _dispatch_json_rpc

        service = _FakeService()
        service.add(_task("t-1"))
        result = _dispatch_json_rpc(service, "tasks/list", {"limit": -1}, "default")
        self.assertEqual(service.list_limits, [1])
        self.assertEqual(len(result["tasks"]), 1)


class MultiTenantOwnershipTests(unittest.TestCase):
    """One A2A bearer token cannot reach another tenant's task (ADR 0008)."""

    def setUp(self) -> None:
        self.service = _FakeService()
        self.policy = TransportPolicy(a2a_tenants={"tok-a": "alpha", "tok-b": "beta"})
        self.client = _client(self.service, policy=self.policy)

    def _headers(self, token: str) -> dict[str, str]:
        return {"A2A-Version": "0.3", "Authorization": f"Bearer {token}"}

    def _send(self, token: str) -> dict:
        response = self.client.post(
            "/message:send", json=_send_body("hello"), headers=self._headers(token),
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_each_token_only_sees_its_own_tasks(self) -> None:
        task_id = self._send("tok-a")["task"]["id"]
        h_a, h_b = self._headers("tok-a"), self._headers("tok-b")

        self.assertEqual(self.client.get(f"/tasks/{task_id}", headers=h_a).status_code, 200)
        self.assertEqual(self.client.get(f"/tasks/{task_id}", headers=h_b).status_code, 404)
        self.assertEqual(self.client.post(f"/tasks/{task_id}:cancel", headers=h_b).status_code, 409)
        self.assertEqual(
            self.client.post(f"/tasks/{task_id}:resume", json={"input": {}}, headers=h_b).status_code,
            409,
        )
        self.assertEqual(self.client.post(f"/tasks/{task_id}:subscribe", headers=h_b).status_code, 404)
        self.assertEqual(self.client.get("/tasks", headers=h_b).json()["tasks"], [])
        self.assertEqual(len(self.client.get("/tasks", headers=h_a).json()["tasks"]), 1)

    def test_an_unknown_token_is_rejected(self) -> None:
        response = self.client.post(
            "/message:send", json=_send_body("hello"), headers=self._headers("not-a-tenant"),
        )
        self.assertEqual(response.status_code, 401)

    def test_single_token_mode_still_requires_that_token(self) -> None:
        client = _client(_FakeService(), policy=TransportPolicy(a2a_token="secret"))
        body = _send_body("hello")
        self.assertEqual(client.post("/message:send", json=body, headers={"A2A-Version": "0.3"}).status_code, 401)
        self.assertEqual(
            client.post("/message:send", json=body,
                        headers={"A2A-Version": "0.3", "Authorization": "Bearer secret"}).status_code,
            200,
        )


if __name__ == "__main__":
    unittest.main()

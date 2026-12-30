"""Client-side coverage for the trusted A2A transport.

``TrustedA2AClient`` only talks to deployment-configured endpoints: anything
else is a policy rejection, and network failures degrade to empty results
rather than raising. (Moved verbatim from ``test_coverage_boost.py`` during
the coverage-file split; submit paths from ``test_coverage_boost2.py``.)
"""
from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from ai_assistant.adapters.a2a_client import (
    RemoteAgentCard,
    TrustedA2AClient,
    is_allowed_a2a_transport,
)
from ai_assistant.domain.security import DataClassification

_TOKEN = "peer-token"


class TrustedA2AClientTests(unittest.TestCase):
    """Test TrustedA2AClient coverage."""

    def test_client_rejects_untrusted_endpoint(self) -> None:
        """Client rejects endpoints not in allowlist."""
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}),
            timeout_seconds=5,
            bearer_token=_TOKEN,
        )
        result = client.submit("https://untrusted.example.com", "supervisor", "test")
        self.assertEqual(result["routing"], "rejected_policy")

    def test_client_accepts_trusted_endpoint(self) -> None:
        """Client accepts endpoints in allowlist."""
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}),
            timeout_seconds=5,
            bearer_token=_TOKEN,
        )
        self.assertIsNotNone(client)

    def test_plain_http_is_rejected_before_bearer_credentials_touch_the_network(self) -> None:
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"http://trusted.example.com"}),
            bearer_token=_TOKEN,
        )
        with patch("ai_assistant.adapters.a2a_client.urlopen") as mock_urlopen:
            result = client.submit("http://trusted.example.com", "supervisor", "test")
            cards = client.discover()
            with self.assertRaisesRegex(ValueError, "requires HTTPS"):
                client._read_card("http://trusted.example.com")
        self.assertEqual(result["routing"], "rejected_policy")
        self.assertIn("HTTPS", result["error"])
        self.assertEqual(cards, {})
        mock_urlopen.assert_not_called()

    def test_explicit_development_override_allows_an_allowlisted_http_peer(self) -> None:
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"http://dev-peer.local"}),
            bearer_token=_TOKEN,
            allow_insecure_http=True,
        )
        card = RemoteAgentCard(
            endpoint="http://dev-peer.local", name="Dev", version="1",
            skills=frozenset({"supervisor"}), streaming=False,
        )
        with patch.object(client, "_read_card", return_value=card) as read_card:
            self.assertEqual(client.discover(), {"http://dev-peer.local": card})
        read_card.assert_called_once_with("http://dev-peer.local")

    def test_a2a_transport_identity_refuses_ambiguous_urls(self) -> None:
        self.assertTrue(is_allowed_a2a_transport("https://peer.example/a2a"))
        self.assertFalse(is_allowed_a2a_transport("http://peer.example/a2a"))
        self.assertTrue(is_allowed_a2a_transport(
            "http://peer.example/a2a", allow_insecure_http=True,
        ))
        for endpoint in (
            "https://user:password@peer.example",
            "https://peer.example/a2a?next=evil",
            "https://peer.example/a2a#fragment",
            "https://peer.example:99999",
            "not-a-url",
        ):
            self.assertFalse(is_allowed_a2a_transport(endpoint), endpoint)

    def test_client_discover_returns_empty_on_network_failure(self) -> None:
        """discover returns empty dict when network fails."""
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://unreachable.example.com"}),
            timeout_seconds=1,
            bearer_token=_TOKEN,
        )
        with patch("ai_assistant.adapters.a2a_client.urlopen") as mock_urlopen:
            mock_urlopen.side_effect = OSError("Network unreachable")
            cards = client.discover()
        self.assertEqual(cards, {})

    def test_missing_outbound_token_refuses_before_network(self) -> None:
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}),
        )
        with patch("ai_assistant.adapters.a2a_client.urlopen") as mock_urlopen:
            result = client.submit(
                "https://trusted.example.com", "supervisor", "hello",
            )
            cards = client.discover()
        self.assertEqual(result["routing"], "rejected_policy")
        self.assertIn("bearer token", result["error"])
        self.assertEqual(cards, {})
        mock_urlopen.assert_not_called()



# ── Submit and discovery paths (moved from test_coverage_boost2) ──

class TrustedA2AClientSubmitTests(unittest.TestCase):
    """Coverage for TrustedA2AClient submit flow."""

    def _client(self) -> TrustedA2AClient:
        return TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}),
            timeout_seconds=5,
            bearer_token=_TOKEN,
        )

    def test_submit_happy_path(self) -> None:
        client = self._client()
        card = RemoteAgentCard(
            endpoint="https://trusted.example.com", name="Agent", version="1.0.0",
            skills=frozenset({"supervisor"}), streaming=False,
        )
        response_body = b'{"task": {"id": "t-1", "status": {"state": "completed"}}}'
        with patch.object(client, "_read_card", return_value=card), patch(
            "ai_assistant.adapters.a2a_client.urlopen"
        ) as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.read.return_value = response_body
            mock_urlopen.return_value = mock_resp

            result = client.submit("https://trusted.example.com", "supervisor", "hello")

        self.assertEqual(result["routing"], "remote_selected")
        self.assertEqual(result["task"]["id"], "t-1")

    def test_submit_rejects_restricted_classification(self) -> None:
        client = self._client()
        result = client.submit(
            "https://trusted.example.com", "supervisor", "secret",
            classification=DataClassification.RESTRICTED,
        )
        self.assertEqual(result["routing"], "rejected_policy")

    def test_submit_rejects_missing_capability(self) -> None:
        client = self._client()
        card = RemoteAgentCard(
            endpoint="https://trusted.example.com", name="Agent", version="1.0.0",
            skills=frozenset({"research"}), streaming=False,
        )
        with patch.object(client, "_read_card", return_value=card):
            result = client.submit("https://trusted.example.com", "supervisor", "hello")
        self.assertEqual(result["routing"], "rejected_no_eligible_agent")

    def test_submit_transport_failure_degraded(self) -> None:
        client = self._client()
        card = RemoteAgentCard(
            endpoint="https://trusted.example.com", name="Agent", version="1.0.0",
            skills=frozenset({"supervisor"}), streaming=False,
        )
        with patch.object(client, "_read_card", return_value=card), patch(
            "ai_assistant.adapters.a2a_client.urlopen",
            side_effect=OSError("network down"),
        ):
            result = client.submit("https://trusted.example.com", "supervisor", "hello")
        self.assertEqual(result["routing"], "degraded_dependency")

    def test_discover_skips_failed_endpoints(self) -> None:
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://a.example.com", "https://b.example.com"}),
            timeout_seconds=5,
            bearer_token=_TOKEN,
        )
        good = RemoteAgentCard(
            endpoint="https://a.example.com", name="A", version="1", skills=frozenset(), streaming=True,
        )

        def _read_card(endpoint: str) -> RemoteAgentCard:
            if endpoint.endswith("b.example.com"):
                msg = "bad card"
                raise ValueError(msg)
            return good

        with patch.object(client, "_read_card", side_effect=_read_card):
            cards = client.discover()
        self.assertEqual(set(cards), {"https://a.example.com"})

    def test_read_card_invalid_payload(self) -> None:
        client = self._client()
        with patch("ai_assistant.adapters.a2a_client.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.read.return_value = b'{"name": 123}'
            mock_urlopen.return_value = mock_resp
            with self.assertRaises(ValueError):
                client._read_card("https://trusted.example.com")

    def test_read_card_no_capabilities(self) -> None:
        client = self._client()
        with patch("ai_assistant.adapters.a2a_client.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.read.return_value = (
                b'{"name": "A", "skills": [{"id": 123}]}'
            )
            mock_urlopen.return_value = mock_resp
            with self.assertRaises(ValueError):
                client._read_card("https://trusted.example.com")


class TraceContextPropagationTests(unittest.TestCase):
    """Outbound A2A calls carry the active trace via W3C ``traceparent``.

    This is the outbound half of propagation: when a span is active the header
    is present and well-formed; when there is nothing valid to propagate the
    header is omitted rather than faked. (Inbound extraction on our own A2A
    routes is not wired yet.)
    """

    _EXPECTED = "00-" + "ab" * 16 + "-" + "cd" * 8 + "-01"

    def test_send_uses_the_standard_route_and_message_context(self) -> None:
        endpoint = "https://trusted.example.com/peer"
        client = TrustedA2AClient(trusted_endpoints=frozenset({endpoint}), bearer_token=_TOKEN)
        card = RemoteAgentCard(endpoint, "Agent", "1.0.0", frozenset({"supervisor"}), False)
        with patch.object(client, "_read_card", return_value=card), patch(
            "ai_assistant.adapters.a2a_client.urlopen",
        ) as opened:
            opened.return_value.__enter__.return_value.read.return_value = b'{"task": {"id": "task"}}'
            client.submit(endpoint, "supervisor", "hello", context_id="thread")
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, endpoint + "/message:send")
        self.assertEqual(request.get_header("A2a-version"), "0.3")
        payload = json.loads(request.data)
        self.assertNotIn("context_id", payload)
        self.assertEqual(payload["message"]["contextId"], "thread")

    def _capture_headers(self) -> dict[str, str]:
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}), timeout_seconds=5,
            bearer_token=_TOKEN,
        )
        card = RemoteAgentCard(
            endpoint="https://trusted.example.com", name="Agent", version="1.0.0",
            skills=frozenset({"supervisor"}), streaming=False,
        )
        with patch.object(client, "_read_card", return_value=card), patch(
            "ai_assistant.adapters.a2a_client.urlopen"
        ) as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.read.return_value = b'{"task": {"id": "t-1"}}'
            mock_urlopen.return_value = mock_resp
            client.submit("https://trusted.example.com", "supervisor", "hello")
        request = mock_urlopen.call_args[0][0]
        return {key.lower(): value for key, value in request.header_items()}

    def test_an_active_span_adds_traceparent(self) -> None:
        with patch(
            "ai_assistant.adapters.a2a_client.current_traceparent", return_value=self._EXPECTED
        ):
            headers = self._capture_headers()
        self.assertEqual(headers["traceparent"], self._EXPECTED)

    def test_nothing_to_propagate_omits_the_header(self) -> None:
        with patch(
            "ai_assistant.adapters.a2a_client.current_traceparent", return_value=None
        ):
            headers = self._capture_headers()
        self.assertNotIn("traceparent", headers)

    def test_every_submit_carries_the_configured_bearer(self) -> None:
        headers = self._capture_headers()
        self.assertEqual(headers["authorization"], f"Bearer {_TOKEN}")


class A2ATransportHardeningTests(unittest.TestCase):
    """The transport itself is bounded: no redirects, no unbounded reads."""

    def test_a_redirect_is_refused_not_followed(self) -> None:
        """A 30x from a trusted peer points at a destination the allowlist
        never approved — following it would be SSRF behind the allowlist."""
        from ai_assistant.adapters.a2a_client import _OPENER
        from ai_assistant.adapters.http_policy import NoRedirect

        handler = next(h for h in _OPENER.handlers if isinstance(h, NoRedirect))
        self.assertIsNone(
            handler.redirect_request(MagicMock(), MagicMock(), 302, "Found", {}, "http://evil.internal/"),
        )

    def test_an_oversized_response_degrades_instead_of_buffering(self) -> None:
        from ai_assistant.adapters.a2a_client import _MAX_RESPONSE_BYTES

        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}), timeout_seconds=5,
            bearer_token=_TOKEN,
        )
        card = RemoteAgentCard(
            endpoint="https://trusted.example.com", name="Agent", version="1.0.0",
            skills=frozenset({"supervisor"}), streaming=False,
        )
        with patch.object(client, "_read_card", return_value=card), patch(
            "ai_assistant.adapters.a2a_client.urlopen"
        ) as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.read.return_value = b"x" * (_MAX_RESPONSE_BYTES + 1)
            mock_urlopen.return_value = mock_resp
            result = client.submit("https://trusted.example.com", "supervisor", "hello")
        self.assertEqual(result["routing"], "degraded_dependency")
        self.assertIn("exceeds", result["error"])
        # The read was capped at the limit + 1 probe byte, never "all of it".
        mock_resp.__enter__.return_value.read.assert_called_once_with(_MAX_RESPONSE_BYTES + 1)

    def test_a_normal_sized_response_still_parses(self) -> None:
        client = TrustedA2AClient(
            trusted_endpoints=frozenset({"https://trusted.example.com"}), timeout_seconds=5,
            bearer_token=_TOKEN,
        )
        card = RemoteAgentCard(
            endpoint="https://trusted.example.com", name="Agent", version="1.0.0",
            skills=frozenset({"supervisor"}), streaming=False,
        )
        with patch.object(client, "_read_card", return_value=card), patch(
            "ai_assistant.adapters.a2a_client.urlopen"
        ) as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.read.return_value = b'{"task": {"id": "t-1"}}'
            mock_urlopen.return_value = mock_resp
            result = client.submit("https://trusted.example.com", "supervisor", "hello")
        self.assertEqual(result["routing"], "remote_selected")


if __name__ == "__main__":
    unittest.main()

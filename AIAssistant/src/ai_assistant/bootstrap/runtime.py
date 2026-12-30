"""Tool gateway adapter built by the composition root (ADR 0001/0003).

This module used to hold a mutable process-global ``_tool_service`` locator that
agent code reached through module-level functions. That hid the dependency and
inverted the layer arrow (``agents`` -> ``bootstrap``). The gateway is now an
explicit object: :class:`PlatformToolGateway` is constructed from the DI
container and injected into the agent engine, MCP adapter and A2A orchestrator.
No module state remains.
"""
from __future__ import annotations

from typing import Any

from ..application.tools import ToolExecutionService
from ..domain.security import Principal, current_principal, principal_for
from ..tools.tool_contract import RUNTIME_UNCONFIGURED_RESULT

# Trusted in-process desktop callers do not bind a principal; they keep the
# historical broad scope set. Remote transports bind a least-privilege principal
# through ``bind_principal`` before the engine runs.
#: The local desktop caller is the platform's trusted user: it holds the
#: elevated scopes, so its clearance is the highest one. The clearance is
#: *derived* from the scopes (``principal_for``) rather than written by hand,
#: so the two can never disagree.
_LOCAL_PRINCIPAL = principal_for(
    "desktop-local",
    frozenset({"project.read", "project.write", "project.execute", "desktop.action"}),
)


class PlatformToolGateway:
    """Implements :class:`ai_assistant.ports.ToolGateway` over the policy gateway.

    ``service`` is injected by :func:`ai_assistant.bootstrap.build_container`.
    A ``None`` service keeps the pre-bootstrap behaviour and reports a
    structured ``runtime_unconfigured`` result instead of raising.
    """

    def __init__(self, service: ToolExecutionService | None = None) -> None:
        self._service = service

    def _principal(self) -> Principal:
        return current_principal() or _LOCAL_PRINCIPAL

    def execute(self, tool_name: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if self._service is None:
            return dict(RUNTIME_UNCONFIGURED_RESULT)
        return self._service.execute(tool_name, parameters, self._principal()).to_dict()

    def execute_approved(self, tool_name: str, parameters: dict[str, Any], approval_token: str = "") -> dict[str, Any]:
        """Execute an approval-gated tool by spending its single-use grant.

        Without a grant covering exactly this invocation the service answers
        ``approval_required``; the token is never interpreted as a blanket
        permission.
        """
        if self._service is None:
            return dict(RUNTIME_UNCONFIGURED_RESULT)
        return self._service.execute(
            tool_name, parameters, self._principal(), approval_token=approval_token,
        ).to_dict()

    def preflight(self, tool_name: str, parameters: dict[str, Any], approval_token: str = "") -> dict[str, Any]:
        """Clear the policy gate for a dispatch that executes elsewhere.

        The remote A2A leg never reaches the local executor, so it runs the
        same validation, scope, classification and single-use grant checks
        here — spending the grant — before it leaves the process. A refusal
        means "do not dispatch".
        """
        if self._service is None:
            return dict(RUNTIME_UNCONFIGURED_RESULT)
        return self._service.preflight(
            tool_name, parameters, self._principal(), approval_token=approval_token,
        ).to_dict()

    def issue_approval_grant(self, tool_name: str, parameters: dict[str, Any], approval_token: str) -> None:
        """Bind a single-use grant to an invocation a user just approved."""
        if self._service is None:
            return
        self._service.issue_approval_grant(tool_name, parameters, approval_token)

    def approval_covers(self, tool_name: str, parameters: dict[str, Any], approval_token: str) -> bool:
        """Non-consuming probe: is this invocation still covered by a grant?"""
        if self._service is None:
            return False
        return self._service.approval_covers(tool_name, parameters, approval_token)


__all__ = ["PlatformToolGateway"]

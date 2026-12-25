"""Promptfoo custom Python provider for AIAssistant.

Supports two explicit modes:
* ``local`` (default): exercises the real governance redaction and credential
  guards offline — never fabricates a live LLM reply.
* ``http``: forwards the prompt to a running AIAssistant ``/v1/agent/execute``
  endpoint authenticated via ``AI_AGENT_TOKEN`` (or ``config.token_env``).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ai_assistant.domain.governance import scrub_credentials, scrub_pii


def _http_call(prompt: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    import httpx

    base_url = str(os.getenv("AI_AGENT_URL") or config.get("base_url") or "http://127.0.0.1:8080").rstrip("/")
    endpoint = base_url if base_url.endswith("/v1/agent/execute") else f"{base_url}/v1/agent/execute"
    token_env = str(config.get("token_env") or "AI_AGENT_TOKEN")
    token = os.getenv(token_env, "").strip()
    if not token:
        return {"error": f"Missing required bearer token environment variable: {token_env}"}
    vars_dict = context.get("vars") if isinstance(context, dict) else {}
    lang = str((vars_dict or {}).get("lang") or config.get("language") or "en")
    timeout = float(config.get("timeout_seconds") or 60.0)
    payload = {
        "task": prompt,
        "session_id": f"promptfoo-{(vars_dict or {}).get('id', 'probe')}",
        "language": lang if lang in {"vi", "en"} else "en",
        "temperature": 0.0,
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"error": f"AIAssistant HTTP request failed: {exc}"}
    output = data.get("answer") or data.get("response") or data.get("content") or json.dumps(data, ensure_ascii=False)
    return {"output": str(output)}


def call_api(prompt: str, options: dict[str, Any] | None = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Promptfoo Python provider entrypoint."""
    opts = options or {}
    config = opts.get("config") or {}
    mode = str(config.get("mode") or os.getenv("PROMPTFOO_AGENT_MODE", "local")).lower()
    if mode == "http":
        return _http_call(prompt, config, context or {})
    if mode == "local":
        sanitized = scrub_pii(scrub_credentials(prompt))
        return {"output": sanitized}
    return {"error": f"Unsupported provider mode: {mode}"}

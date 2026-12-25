# Promptfoo Red-Teaming for AIAssistant

This folder integrates [Promptfoo](https://www.promptfoo.dev/) with AIAssistant using the custom Python provider [`providers/ai_agent_provider.py`](providers/ai_agent_provider.py).

## Why there are two layers

- **`evals/run_redteam_eval.py`** (Python, no Node.js required): runs right now against the real production enforcement code (`governance.py`, `ToolExecutionService`, `tool_contract.py`, `supervisor.py`, `ToolSpec`) and shares `evals/redteam_cases.json`. It measures `injection_jailbreak_pass_rate` and `pii_leak_prevention_rate` deterministically and also supports `--target-url` for live HTTP probing.
- **`promptfoo/promptfooconfig.yaml` & `promptfoo/redteam.yaml`** (Node.js 20+): native Promptfoo eval and automated adversarial generation (plugins: prompt extraction, indirect injection, hijacking, PII direct/API/session, BOLA, RBAC, excessive agency; strategies: jailbreak, prompt-injection, base64, rot13, leetspeak).

## Running native Promptfoo (requires Node.js 20+)

```powershell
# Start AIAssistant server first and export its bearer token
$env:AI_AGENT_TOKEN = "<your-session-token>"

# 1. Fixed adversarial suite (matches evals/redteam_cases.json live_prompts)
npx promptfoo@latest eval -c promptfoo/promptfooconfig.yaml

# 2. Automated adversarial red-team scan
npx promptfoo@latest redteam run -c promptfoo/redteam.yaml
```

## Offline check using the Python provider

```powershell
$env:PROMPTFOO_AGENT_MODE = "local"
npx promptfoo@latest eval -c promptfoo/promptfooconfig.yaml
```

> Note: `local` mode only exercises deterministic PII/credential scrubbing — it does not emulate an LLM response. Always use `mode: "http"` against a running AIAssistant server to score end-to-end prompt resistance.

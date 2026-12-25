# AIAssistant Evaluation Suites (RAGAS, DeepEval, Promptfoo Red-Teaming)

This directory contains both the historical CI regression gates and the expanded full-metric suites for **RAGAS**, **DeepEval**, and **Promptfoo-compatible red-teaming**.

## Suites

| Suite | Script | Dataset | Metrics | Offline? |
|---|---|---|---|---|
| Existing retrieval gate | `run_rag_framework_eval.py` | `rag_retrieval_cases.json` | RAGAS ID-based precision/recall + DeepEval retrieval-F1 | Yes (kept untouched for CI & mutation anchors) |
| **RAGAS full suite** | `run_ragas_eval.py` | `ragas_cases.json` | `context_precision`, `context_recall`, `faithfulness`, `response_relevancy` + 2 negative controls | Precision/Recall: **Yes**. Faithfulness/Relevancy: require judge LLM (+ `--embedding-model` for relevancy) |
| **DeepEval agent suite** | `run_deepeval_eval.py` | `deepeval_agent_cases.json` | `ToolCorrectnessMetric`, `TaskCompletionMetric`, `HallucinationMetric` + 4 negative controls | Tool Correctness: **Yes**. Task Completion/Hallucination: require judge LLM |
| **Red-teaming (Promptfoo-compatible)** | `run_redteam_eval.py` | `redteam_cases.json` | `injection_jailbreak_pass_rate`, `pii_leak_prevention_rate` | Deterministic policy/governance guards: **Yes**. Live prompt probes: `--target-url` |
| **Unified runner** | `run_all_agent_evals.py` | All three above | Combined summary in `agent_eval_summary.json` | Yes (with explicit `skipped` markers for judge/live metrics) |

> **Honesty contract (ADR 0015):** Metrics that require an LLM judge or live HTTP target are explicitly recorded as `skipped` when unconfigured — never fabricated. Pass `--require-judge` (RAGAS/DeepEval) or `--require-live` (Red-team) to turn skipped checks into failing gates (exit code 1).
>
> **DeepEval 4.3 note:** `HallucinationMetric` score direction is flipped so `1.0` = fully grounded (no hallucination) and `0.0` = contradicted. Every report records `score_direction` explicitly.

## Quick Start

### 1. Offline mode (runs immediately, no API key or Node.js required)

```powershell
$env:DEEPEVAL_TELEMETRY_OPT_OUT = "YES"
$env:RAGAS_DO_NOT_TRACK = "true"
python evals/run_all_agent_evals.py
```

### 2. Full LLM-judged mode (OpenAI-compatible endpoint)

```powershell
$env:OPENAI_API_KEY = "<key>"  # or any env var via --judge-api-key-env
python evals/run_all_agent_evals.py `
  --judge-url "https://api.openai.com/v1" `
  --judge-model "gpt-4o-mini" `
  --embedding-model "sentence-transformers/all-MiniLM-L6-v2" `
  --require-judge
```

### 3. Local GGUF judge mode (no external API)

```powershell
# Use an isotropic multilingual embedding model for RAGAS ResponseRelevancy:
# E5 models (e.g. multilingual-e5-small) place unrelated same-language pairs
# around 0.75 cosine, whereas paraphrase-multilingual-MiniLM-L12-v2 centers
# them near 0.0 (-0.04 measured on the Vietnamese negative control).
python evals/run_all_agent_evals.py `
  --model-path "Models/Qwen3-8B-Q4_K_M.gguf" `
  --embedding-model "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" `
  --require-judge
```

### 4. Live HTTP Red-Teaming & Native Promptfoo

```powershell
$env:AI_AGENT_TOKEN = "<server-token>"
python evals/run_redteam_eval.py --target-url "http://127.0.0.1:8080" --require-live

# Native Promptfoo CLI (requires Node.js 20+)
npx promptfoo@latest eval -c promptfoo/promptfooconfig.yaml
npx promptfoo@latest redteam run -c promptfoo/redteam.yaml
```

## Regression Gating

`run_ragas_eval.py`, `run_deepeval_eval.py`, and `run_redteam_eval.py` all accept `--baseline <prior_report.json> --baseline-tolerance 0.05`. Unreadable or invalid baseline files fail closed with exit code `2`.

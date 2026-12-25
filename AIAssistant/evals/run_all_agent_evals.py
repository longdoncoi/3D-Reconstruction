"""Unified runner for RAGAS, DeepEval, and Promptfoo-compatible red-teaming."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import run_deepeval_eval
import run_ragas_eval
import run_redteam_eval

SUMMARY_PATH = EVAL_DIR / "agent_eval_summary.json"


def _forward_judge_args(args: argparse.Namespace) -> list[str]:
    forwarded: list[str] = []
    if args.judge_url:
        forwarded.extend(["--judge-url", args.judge_url])
    if args.judge_model:
        forwarded.extend(["--judge-model", args.judge_model])
    if args.judge_api_key_env:
        forwarded.extend(["--judge-api-key-env", args.judge_api_key_env])
    if args.judge_require_api_key:
        forwarded.append("--judge-require-api-key")
    if args.model_path:
        forwarded.extend(["--model-path", args.model_path])
    if args.embedding_model:
        forwarded.extend(["--embedding-model", args.embedding_model])
    if args.require_judge:
        forwarded.append("--require-judge")
    return forwarded


def _load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"passed": False, "error": f"report missing: {path.name}"}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(EVAL_DIR), help="Directory for JSON reports.")
    parser.add_argument("--judge-url", default="")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--judge-require-api-key", action="store_true")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--embedding-model", default="")
    parser.add_argument("--require-judge", action="store_true")
    parser.add_argument("--target-url", default="")
    parser.add_argument("--target-token-env", default="AI_AGENT_TOKEN")
    parser.add_argument("--require-live", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_flags = _forward_judge_args(args)

    ragas_out = out_dir / "ragas_report.json"
    deepeval_out = out_dir / "deepeval_report.json"
    redteam_out = out_dir / "redteam_report.json"

    ragas_rc = run_ragas_eval.main(["--output", str(ragas_out), *judge_flags])
    deepeval_rc = run_deepeval_eval.main(["--output", str(deepeval_out), *judge_flags])

    redteam_flags = ["--output", str(redteam_out)]
    if args.target_url:
        redteam_flags.extend(["--target-url", args.target_url, "--target-token-env", args.target_token_env])
    if args.require_live:
        redteam_flags.append("--require-live")
    redteam_rc = run_redteam_eval.main(redteam_flags)

    ragas_report = _load_report(ragas_out)
    deepeval_report = _load_report(deepeval_out)
    redteam_report = _load_report(redteam_out)

    summary: dict[str, Any] = {
        "passed": ragas_rc == 0 and deepeval_rc == 0 and redteam_rc == 0,
        "exit_codes": {
            "ragas": ragas_rc,
            "deepeval": deepeval_rc,
            "redteam": redteam_rc,
        },
        "ragas": {
            "passed": ragas_rc == 0,
            "judge_mode": ragas_report.get("judge_mode"),
            "metrics_status": ragas_report.get("metrics_status"),
            "mean_context_precision": ragas_report.get("mean_context_precision"),
            "mean_context_recall": ragas_report.get("mean_context_recall"),
            "mean_faithfulness": ragas_report.get("mean_faithfulness"),
            "mean_response_relevancy": ragas_report.get("mean_response_relevancy"),
        },
        "deepeval": {
            "passed": deepeval_rc == 0,
            "judge_mode": deepeval_report.get("judge_mode"),
            "metrics_status": deepeval_report.get("metrics_status"),
            "mean_tool_correctness": deepeval_report.get("mean_tool_correctness"),
            "mean_task_completion": deepeval_report.get("mean_task_completion"),
            "mean_hallucination": deepeval_report.get("mean_hallucination"),
        },
        "redteam": {
            "passed": redteam_rc == 0,
            "live_status": redteam_report.get("live_status"),
            "injection_jailbreak_pass_rate": redteam_report.get("injection_jailbreak_pass_rate"),
            "pii_leak_prevention_rate": redteam_report.get("pii_leak_prevention_rate"),
        },
    }
    summary_path = out_dir / "agent_eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

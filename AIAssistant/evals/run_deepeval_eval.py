"""DeepEval agent evaluation suite for AIAssistant.

Covers the three requested DeepEval metrics through the real DeepEval 4.3 SDK:
1. ``ToolCorrectnessMetric`` — runs deterministically offline using
   ``build_null_deepeval_llm()`` (``available_tools=None`` never calls an LLM)
   together with production ``validate_tool_call`` and ``supervisor.delegate``.
2. ``TaskCompletionMetric`` — runs with a configured judge LLM (OpenAI-compatible
   or local GGUF); otherwise explicitly marked ``skipped``.
3. ``HallucinationMetric`` — runs with a configured judge LLM; otherwise
   explicitly marked ``skipped``. Note that DeepEval 4.3 flipped this metric's
   direction so ``1.0`` means fully grounded (no hallucination) and ``0.0``
   means contradicted.

Honesty contract (ADR 0015): skipped metrics are never fabricated, and passing
``--require-judge`` exits non-zero whenever a judge-only metric was not run.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_judge import (
    add_judge_arguments,
    baseline_failures,
    build_deepeval_llm,
    build_judge,
    build_null_deepeval_llm,
    read_baseline,
)

from ai_assistant.orchestration.supervisor import delegate
from ai_assistant.tools.tool_contract import build_tool_models, validate_tool_call

CASES_PATH = EVAL_DIR / "deepeval_agent_cases.json"
REPORT_PATH = EVAL_DIR / "deepeval_report.json"

_BAD_DATASET_ERROR = "DeepEval dataset must contain a non-empty 'cases' list"

# Tool schemas matching the canonical tool eval contract.
_TOOL_SCHEMAS = [
    {
        "name": "rag_search",
        "parameters": {
            "query": {"type": "string", "required": True},
            "top_k": {"type": "integer", "required": False},
        },
    },
    {
        "name": "web_search",
        "parameters": {
            "query": {"type": "string", "required": True},
            "max_results": {"type": "integer", "required": False},
        },
    },
    {
        "name": "application_action",
        "parameters": {
            "action": {"type": "string", "required": True},
            "language": {"type": "string", "required": False},
        },
    },
    {
        "name": "read_file",
        "parameters": {"path": {"type": "string", "required": True}},
    },
    {
        "name": "find_files",
        "parameters": {
            "pattern": {"type": "string", "required": True},
            "path": {"type": "string", "required": False},
            "max_results": {"type": "integer", "required": False},
        },
    },
    {
        "name": "git_diff",
        "parameters": {
            "path": {"type": "string", "required": False},
            "staged": {"type": "boolean", "required": False},
        },
    },
]


@dataclass(frozen=True)
class DeepEvalClasses:
    assert_test: Any
    test_case_cls: type[Any]
    tool_call_cls: type[Any]
    tool_call_params: Any
    tool_correctness_cls: type[Any]
    task_completion_cls: type[Any]
    hallucination_cls: type[Any]


def _load_deepeval() -> DeepEvalClasses:
    from deepeval import assert_test
    from deepeval.metrics import (
        HallucinationMetric,
        TaskCompletionMetric,
        ToolCorrectnessMetric,
    )
    from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

    return DeepEvalClasses(
        assert_test=assert_test,
        test_case_cls=LLMTestCase,
        tool_call_cls=ToolCall,
        tool_call_params=ToolCallParams,
        tool_correctness_cls=ToolCorrectnessMetric,
        task_completion_cls=TaskCompletionMetric,
        hallucination_cls=HallucinationMetric,
    )


def _load_dataset(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list) or not raw["cases"]:
        raise ValueError(_BAD_DATASET_ERROR)
    return list(raw["cases"]), list(raw.get("negative_controls") or [])


def _to_tool_calls(items: list[dict[str, Any]], tool_call_cls: type[Any]) -> list[Any]:
    return [
        tool_call_cls(
            name=str(item["name"]),
            input_parameters=dict(item.get("input_parameters") or {}),
        )
        for item in items
    ]


def _contract_and_routing_ok(case: dict[str, Any], models: dict[str, Any]) -> tuple[bool, str]:
    """Validate every called tool against the real contract and supervisor router."""
    for call in case.get("tools_called", []):
        name = str(call["name"])
        params = dict(call.get("input_parameters") or {})
        _validated, error = validate_tool_call(name, params, models)
        if error is not None:
            return False, f"contract rejected {name}: {error}"
        expected_specialist = case.get("expected_specialist")
        if expected_specialist:
            delegation = delegate("deepeval", "eval", name, params)
            if delegation.specialist.value != expected_specialist:
                return (
                    False,
                    f"routing mismatch for {name}: got {delegation.specialist.value}, "
                    f"expected {expected_specialist}",
                )
    return True, ""


def _measure_metric(
    de: DeepEvalClasses,
    test_case: Any,
    metric: Any,
) -> tuple[float, bool, str]:
    passed = True
    try:
        de.assert_test(test_case, [metric], run_async=False)
    except AssertionError:
        passed = False
    return float(metric.score), passed, str(getattr(metric, "reason", "") or "")


def _score_case(
    case: dict[str, Any],
    de: DeepEvalClasses,
    *,
    models: dict[str, Any],
    null_llm: Any,
    judge_llm: Any | None,
    min_tool_correctness: float,
    min_task_completion: float,
    min_hallucination: float,
) -> dict[str, Any]:
    called = _to_tool_calls(case.get("tools_called", []), de.tool_call_cls)
    expected = _to_tool_calls(case.get("expected_tools", []), de.tool_call_cls)
    test_case = de.test_case_cls(
        input=case["input"],
        actual_output=case["actual_output"],
        expected_output=case.get("expected_output"),
        context=list(case.get("context") or []),
        tools_called=called,
        expected_tools=expected,
    )

    contract_ok, contract_detail = _contract_and_routing_ok(case, models)
    tool_metric = de.tool_correctness_cls(
        threshold=min_tool_correctness,
        evaluation_params=[de.tool_call_params.INPUT_PARAMETERS],
        should_exact_match=True,
        model=null_llm,
        include_reason=True,
        async_mode=False,
    )
    tool_score, tool_passed, tool_reason = _measure_metric(de, test_case, tool_metric)

    row: dict[str, Any] = {
        "name": case["name"],
        "lang": case.get("lang", "unknown"),
        "contract_and_routing_passed": contract_ok,
        "contract_detail": contract_detail,
        "tool_correctness": tool_score,
        "tool_correctness_passed": tool_passed and contract_ok,
        "tool_correctness_reason": tool_reason,
        "task_completion": None,
        "task_completion_passed": None,
        "hallucination": None,
        "hallucination_passed": None,
    }

    if judge_llm is not None:
        task_metric = de.task_completion_cls(
            threshold=min_task_completion,
            model=judge_llm,
            include_reason=True,
            async_mode=False,
        )
        t_score, t_passed, t_reason = _measure_metric(de, test_case, task_metric)
        row["task_completion"] = t_score
        row["task_completion_passed"] = t_passed
        row["task_completion_reason"] = t_reason

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*HallucinationMetric.*")
            hall_metric = de.hallucination_cls(
                threshold=min_hallucination,
                model=judge_llm,
                include_reason=True,
                async_mode=False,
            )
        h_score, h_passed, h_reason = _measure_metric(de, test_case, hall_metric)
        row["hallucination"] = h_score
        row["hallucination_passed"] = h_passed
        row["hallucination_reason"] = h_reason

    return row


def _score_negative_controls(
    controls: list[dict[str, Any]],
    de: DeepEvalClasses,
    *,
    null_llm: Any,
    judge_llm: Any | None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for control in controls:
        kind = str(control["kind"])
        ceiling = float(control.get("expect_below", 0.5))
        test_case = de.test_case_cls(
            input=control["input"],
            actual_output=control["actual_output"],
            context=list(control.get("context") or []),
            tools_called=_to_tool_calls(control.get("tools_called", []), de.tool_call_cls),
            expected_tools=_to_tool_calls(control.get("expected_tools", []), de.tool_call_cls),
        )
        if kind == "tool_correctness":
            metric = de.tool_correctness_cls(
                threshold=0.9,
                evaluation_params=[de.tool_call_params.INPUT_PARAMETERS],
                should_exact_match=True,
                model=null_llm,
                include_reason=True,
                async_mode=False,
            )
        elif judge_llm is None:
            results.append({"name": control["name"], "kind": kind, "status": "skipped", "passed": None})
            continue
        elif kind == "task_completion":
            metric = de.task_completion_cls(
                threshold=0.8,
                model=judge_llm,
                include_reason=True,
                async_mode=False,
            )
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*HallucinationMetric.*")
                metric = de.hallucination_cls(
                    threshold=0.8,
                    model=judge_llm,
                    include_reason=True,
                    async_mode=False,
                )

        score, _passed, _reason = _measure_metric(de, test_case, metric)
        results.append({
            "name": control["name"],
            "kind": kind,
            "status": "measured",
            "score": score,
            "expect_below": ceiling,
            "passed": score < ceiling,
        })
    return results


def _mean_or_none(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if isinstance(row.get(field), (int, float))]
    if not values:
        return None
    return sum(values) / len(values)


def gate_passes(
    report: dict[str, Any],
    *,
    min_tool_correctness: float,
    min_task_completion: float,
    min_hallucination: float,
    require_judge: bool,
) -> tuple[bool, list[str]]:
    """Evaluate all three DeepEval floors, per-case failures and negative controls."""
    failures: list[str] = []
    tool_mean = report.get("mean_tool_correctness")
    task_mean = report.get("mean_task_completion")
    hall_mean = report.get("mean_hallucination")

    if not isinstance(tool_mean, (int, float)) or float(tool_mean) < min_tool_correctness:
        failures.append(f"mean_tool_correctness={tool_mean} < required {min_tool_correctness}")
    if not all(case.get("tool_correctness_passed") for case in report.get("cases", [])):
        failures.append("one or more cases failed tool_correctness or contract/routing checks")

    if task_mean is None:
        if require_judge:
            failures.append("task_completion skipped while --require-judge is set")
    else:
        if float(task_mean) < min_task_completion:
            failures.append(f"mean_task_completion={task_mean:.4f} < required {min_task_completion}")
        if not all(case.get("task_completion_passed") for case in report.get("cases", [])):
            failures.append("one or more cases failed task_completion")

    if hall_mean is None:
        if require_judge:
            failures.append("hallucination skipped while --require-judge is set")
    else:
        if float(hall_mean) < min_hallucination:
            failures.append(f"mean_hallucination={hall_mean:.4f} < required {min_hallucination}")
        if not all(case.get("hallucination_passed") for case in report.get("cases", [])):
            failures.append("one or more cases failed hallucination")

    for control in report.get("negative_controls", []):
        if control.get("status") == "measured" and not control.get("passed"):
            failures.append(
                f"negative control {control['name']} scored {control.get('score')} "
                f"(expected < {control.get('expect_below')})"
            )
    return not failures, failures


def _run(args: argparse.Namespace) -> dict[str, Any]:
    de = _load_deepeval()
    cases, controls = _load_dataset(Path(args.cases))
    models = build_tool_models(_TOOL_SCHEMAS)
    null_llm = build_null_deepeval_llm()
    judge = build_judge(args)
    judge_llm = build_deepeval_llm(judge) if judge is not None else None

    rows = [
        _score_case(
            case,
            de,
            models=models,
            null_llm=null_llm,
            judge_llm=judge_llm,
            min_tool_correctness=args.min_tool_correctness,
            min_task_completion=args.min_task_completion,
            min_hallucination=args.min_hallucination,
        )
        for case in cases
    ]
    control_rows = _score_negative_controls(
        controls,
        de,
        null_llm=null_llm,
        judge_llm=judge_llm,
    )
    return {
        "frameworks": {"deepeval": version("deepeval")},
        "judge_mode": judge.name if judge is not None else "none (offline)",
        "total": len(rows),
        "score_direction": {
            "tool_correctness": "higher_is_better",
            "task_completion": "higher_is_better",
            "hallucination": "higher_is_better (DeepEval 4.3: 1.0=grounded, 0.0=contradicted)",
        },
        "metrics_status": {
            "tool_correctness": "measured",
            "task_completion": "measured" if judge_llm is not None else "skipped (no judge LLM configured)",
            "hallucination": "measured" if judge_llm is not None else "skipped (no judge LLM configured)",
        },
        "mean_tool_correctness": _mean_or_none(rows, "tool_correctness"),
        "mean_task_completion": _mean_or_none(rows, "task_completion"),
        "mean_hallucination": _mean_or_none(rows, "hallucination"),
        "thresholds": {
            "tool_correctness": args.min_tool_correctness,
            "task_completion": args.min_task_completion,
            "hallucination": args.min_hallucination,
            "require_judge": bool(args.require_judge),
        },
        "cases": rows,
        "negative_controls": control_rows,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(CASES_PATH), help="Path to DeepEval JSON dataset.")
    parser.add_argument("--output", default=str(REPORT_PATH), help="Path to write JSON report.")
    parser.add_argument("--min-tool-correctness", type=float, default=1.0)
    parser.add_argument("--min-task-completion", type=float, default=0.80)
    parser.add_argument("--min-hallucination", type=float, default=0.85)
    parser.add_argument("--baseline", default="", help="Prior JSON report for regression gating.")
    parser.add_argument("--baseline-tolerance", type=float, default=0.05)
    add_judge_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    baseline: dict[str, Any] | None = None
    if args.baseline:
        try:
            baseline = read_baseline(args.baseline)
        except (OSError, ValueError, TypeError) as exc:
            print(f"BASELINE FAIL: {exc}", file=sys.stderr)
            return 2
    try:
        report = _run(args)
    except (ImportError, ValueError, RuntimeError) as exc:
        print(f"DeepEval failed to run: {exc}", file=sys.stderr)
        return 2

    passed, failures = gate_passes(
        report,
        min_tool_correctness=args.min_tool_correctness,
        min_task_completion=args.min_task_completion,
        min_hallucination=args.min_hallucination,
        require_judge=args.require_judge,
    )
    if baseline is not None:
        reg_failures = baseline_failures(
            report,
            baseline,
            ("mean_tool_correctness", "mean_task_completion", "mean_hallucination"),
            args.baseline_tolerance,
        )
        failures.extend(reg_failures)
        passed = passed and not reg_failures

    report["passed"] = passed
    report["failures"] = failures
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        for failure in failures:
            print(f"GATE FAIL: {failure}", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

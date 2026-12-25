"""Unit tests for the DeepEval agent evaluation suite."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "evals" / "run_deepeval_eval.py"
_CASES = Path(__file__).resolve().parents[2] / "evals" / "deepeval_agent_cases.json"
_LOAD_ERROR = "cannot load run_deepeval_eval"
_RUN_SDK_TESTS = os.getenv("AI_RUN_RAG_FRAMEWORK_TESTS") == "1"


def _load_eval():
    spec = importlib.util.spec_from_file_location("run_deepeval_eval", _SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(_LOAD_ERROR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class DeepEvalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eval = _load_eval()

    @staticmethod
    def _report(
        *,
        tool_mean: float = 1.0,
        task_mean: float | None = 0.90,
        hall_mean: float | None = 0.95,
        cases: list[dict[str, object]] | None = None,
        controls: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        default_cases = [
            {
                "tool_correctness_passed": True,
                "task_completion_passed": True,
                "hallucination_passed": True,
            }
        ]
        return {
            "mean_tool_correctness": tool_mean,
            "mean_task_completion": task_mean,
            "mean_hallucination": hall_mean,
            "cases": cases if cases is not None else default_cases,
            "negative_controls": controls or [],
        }

    def test_dataset_covers_both_languages_and_all_metric_controls(self) -> None:
        payload = json.loads(_CASES.read_text(encoding="utf-8"))
        self.assertEqual({case["lang"] for case in payload["cases"]}, {"vi", "en"})
        kinds = {item["kind"] for item in payload["negative_controls"]}
        self.assertEqual(kinds, {"tool_correctness", "hallucination", "task_completion"})

    def test_gate_cannot_hide_single_case_failure(self) -> None:
        report = self._report(
            cases=[
                {"tool_correctness_passed": True, "task_completion_passed": True, "hallucination_passed": True},
                {"tool_correctness_passed": False, "task_completion_passed": True, "hallucination_passed": True},
            ]
        )
        ok, failures = self.eval.gate_passes(
            report,
            min_tool_correctness=0.5,
            min_task_completion=0.8,
            min_hallucination=0.85,
            require_judge=True,
        )
        self.assertFalse(ok)
        self.assertTrue(any("tool_correctness" in item for item in failures))

    def test_gate_fails_closed_when_judge_required_and_skipped(self) -> None:
        ok, failures = self.eval.gate_passes(
            self._report(task_mean=None, hall_mean=None),
            min_tool_correctness=1.0,
            min_task_completion=0.8,
            min_hallucination=0.85,
            require_judge=True,
        )
        self.assertFalse(ok)
        self.assertEqual(len(failures), 2)

    @unittest.skipUnless(_RUN_SDK_TESTS, "requires requirements-eval.lock environment")
    def test_offline_deepeval_measures_tool_correctness_and_skips_judge_metrics(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "deepeval.json"
            rc = self.eval.main(["--output", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["mean_tool_correctness"], 1.0)
            self.assertIn("higher_is_better", data["score_direction"]["hallucination"])
            self.assertTrue(data["metrics_status"]["task_completion"].startswith("skipped"))
            self.assertTrue(data["metrics_status"]["hallucination"].startswith("skipped"))


if __name__ == "__main__":
    unittest.main()

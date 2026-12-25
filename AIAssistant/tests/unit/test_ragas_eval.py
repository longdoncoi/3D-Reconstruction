"""Unit tests for the full 4-metric RAGAS evaluation suite."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "evals" / "run_ragas_eval.py"
_CASES = Path(__file__).resolve().parents[2] / "evals" / "ragas_cases.json"
_LOAD_ERROR = "cannot load run_ragas_eval"
_RUN_SDK_TESTS = os.getenv("AI_RUN_RAG_FRAMEWORK_TESTS") == "1"


def _load_eval():
    spec = importlib.util.spec_from_file_location("run_ragas_eval", _SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(_LOAD_ERROR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RagasEvalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eval = _load_eval()

    @staticmethod
    def _report(
        *,
        precision: float = 0.95,
        recall: float = 1.0,
        faithfulness: float | None = 0.92,
        relevancy: float | None = 0.88,
        controls: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        return {
            "mean_context_precision": precision,
            "mean_context_recall": recall,
            "mean_faithfulness": faithfulness,
            "mean_response_relevancy": relevancy,
            "negative_controls": controls or [],
        }

    def test_dataset_contains_bilingual_cases_and_negative_controls(self) -> None:
        payload = json.loads(_CASES.read_text(encoding="utf-8"))
        langs = {case["lang"] for case in payload["cases"]}
        self.assertEqual(langs, {"vi", "en"})
        self.assertGreaterEqual(len(payload["cases"]), 6)
        control_kinds = {item["kind"] for item in payload["negative_controls"]}
        self.assertEqual(control_kinds, {"faithfulness", "relevancy"})

    def test_gate_passes_all_four_metrics(self) -> None:
        ok, failures = self.eval.gate_passes(
            self._report(),
            min_precision=0.90,
            min_recall=0.95,
            min_faithfulness=0.85,
            min_relevancy=0.80,
            require_judge=True,
        )
        self.assertTrue(ok)
        self.assertEqual(failures, [])

    def test_gate_fails_closed_when_judge_required_and_skipped(self) -> None:
        ok, failures = self.eval.gate_passes(
            self._report(faithfulness=None, relevancy=None),
            min_precision=0.90,
            min_recall=0.95,
            min_faithfulness=0.85,
            min_relevancy=0.80,
            require_judge=True,
        )
        self.assertFalse(ok)
        self.assertEqual(len(failures), 2)

    def test_gate_catches_negative_control_failure_and_floor_regression(self) -> None:
        report = self._report(
            faithfulness=0.60,
            controls=[{"name": "neg_halluc", "status": "measured", "score": 0.9, "expect_below": 0.5, "passed": False}],
        )
        ok, failures = self.eval.gate_passes(
            report,
            min_precision=0.90,
            min_recall=0.95,
            min_faithfulness=0.85,
            min_relevancy=0.80,
            require_judge=False,
        )
        self.assertFalse(ok)
        self.assertEqual(len(failures), 2)

    @unittest.skipUnless(_RUN_SDK_TESTS, "requires requirements-eval.lock environment")
    def test_offline_ragas_run_measures_precision_and_recall(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ragas.json"
            rc = self.eval.main(["--output", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["metrics_status"]["context_precision"], "measured")
            self.assertEqual(data["metrics_status"]["context_recall"], "measured")
            self.assertTrue(data["metrics_status"]["faithfulness"].startswith("skipped"))


if __name__ == "__main__":
    unittest.main()

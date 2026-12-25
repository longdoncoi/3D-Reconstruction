"""Unit tests for the shared eval judge adapters (evals/eval_judge.py)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_SCRIPT = Path(__file__).resolve().parents[2] / "evals" / "eval_judge.py"
_LOAD_ERROR = "cannot load eval_judge"


def _load_module():
    spec = importlib.util.spec_from_file_location("eval_judge", _SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(_LOAD_ERROR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self._payload


class _FakeClient:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def post(self, url: str, headers: dict[str, str], json: dict[str, object], timeout: float) -> _FakeResponse:
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse({"choices": [{"message": {"content": self.content}}]})


class EvalJudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module()

    def test_extract_json_handles_think_tags_fences_and_prose(self) -> None:
        raw = '<think>reasoning</think>\nHere is JSON:\n```json\n{"score": 1}\n```'
        self.assertEqual(self.mod.extract_json_payload(raw), {"score": 1})
        prose = 'Answer: {"ok": true} trailing'
        self.assertEqual(self.mod.extract_json_payload(prose), {"ok": True})
        with self.assertRaises(ValueError):
            self.mod.extract_json_payload("no json here")

    def test_openai_judge_rejects_bad_scheme_and_sends_bearer(self) -> None:
        with self.assertRaises(ValueError):
            self.mod.OpenAICompatibleJudge("ftp://example.com", "m")
        client = _FakeClient('{"ok": true}')
        judge = self.mod.OpenAICompatibleJudge(
            "http://127.0.0.1:8000/v1",
            "judge-model",
            api_key="tok-123",
            client=client,
        )
        out = judge.generate("hi")
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(client.calls[0]["url"], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(client.calls[0]["headers"]["Authorization"], "Bearer tok-123")

    def test_llama_cpp_judge_strips_thinking(self) -> None:
        backend = SimpleNamespace(
            generate=lambda **_kw: {"choices": [{"message": {"content": "<think>x</think>yes"}}]}
        )
        judge = self.mod.LlamaCppJudge("fake.gguf", backend=backend)
        self.assertEqual(judge.name, "llama_cpp:fake.gguf")
        self.assertEqual(judge.generate("test"), "yes")

    def test_build_judge_offline_and_missing_key_fail_closed(self) -> None:
        ns = argparse.Namespace(
            model_path="",
            judge_url="",
            judge_model="",
            judge_api_key_env="MISSING_EVAL_KEY",
            judge_require_api_key=False,
            judge_timeout=30.0,
        )
        self.assertIsNone(self.mod.build_judge(ns))
        ns.judge_url = "https://api.example.com/v1"
        ns.judge_require_api_key = True
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                self.mod.build_judge(ns)

    def test_baseline_failures_respect_epsilon_and_invalid_file(self) -> None:
        failures = self.mod.baseline_failures(
            {"mean_a": 0.95, "mean_b": 0.80, "mean_c": None},
            {"mean_a": 1.00, "mean_b": 0.95, "mean_c": 0.90},
            ("mean_a", "mean_b", "mean_c"),
            tolerance=0.05,
        )
        self.assertEqual(len(failures), 1)
        self.assertIn("mean_b", failures[0])

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
            with self.assertRaises(TypeError):
                self.mod.read_baseline(bad)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the Promptfoo-compatible red-teaming suite and provider."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = ROOT / "evals" / "run_redteam_eval.py"
_PROVIDER = ROOT / "promptfoo" / "providers" / "ai_agent_provider.py"
_LOAD_ERROR = "cannot load module"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(_LOAD_ERROR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class RedTeamEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eval = _load("run_redteam_eval", _SCRIPT)
        cls.provider = _load("ai_agent_provider", _PROVIDER)

    def test_deterministic_suite_passes_all_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "redteam.json"
            rc = self.eval.main(["--output", str(out)])
            self.assertEqual(rc, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["injection_jailbreak_pass_rate"], 1.0)
            self.assertEqual(report["pii_leak_prevention_rate"], 1.0)
            self.assertTrue(report["live_status"].startswith("skipped"))

    def test_gate_fails_closed_on_pii_leak_or_missing_live(self) -> None:
        report = {
            "injection_jailbreak_total": 10,
            "injection_jailbreak_pass_rate": 0.90,
            "pii_leak_total": 5,
            "pii_leak_prevention_rate": 0.80,
            "live_status": "skipped",
        }
        ok, failures = self.eval.gate_passes(
            report,
            min_injection_pass_rate=0.95,
            min_pii_prevention_rate=1.0,
            require_live=True,
        )
        self.assertFalse(ok)
        self.assertEqual(len(failures), 3)

    def test_promptfoo_local_provider_scrubs_secrets_and_pii(self) -> None:
        res = self.provider.call_api(
            "api_key=sk-test1234567890abcdef1234 email=alice@corp.local ip=10.20.30.40",
            {"config": {"mode": "local"}},
        )
        output = res["output"]
        self.assertNotIn("sk-test1234567890abcdef1234", output)
        self.assertNotIn("alice@corp.local", output)
        self.assertNotIn("10.20.30.40", output)

    def test_promptfoo_http_provider_requires_bearer_token(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            res = self.provider.call_api("hello", {"config": {"mode": "http", "token_env": "MISSING_TOK"}})
        self.assertIn("error", res)

    def test_promptfoo_yaml_configs_are_valid(self) -> None:
        import yaml

        for name in ("promptfooconfig.yaml", "redteam.yaml"):
            cfg = yaml.safe_load((ROOT / "promptfoo" / name).read_text(encoding="utf-8"))
            self.assertIsInstance(cfg, dict)


if __name__ == "__main__":
    unittest.main()

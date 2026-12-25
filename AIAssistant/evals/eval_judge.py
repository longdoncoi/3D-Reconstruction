"""Shared LLM-judge and embedding adapters for RAGAS and DeepEval suites.

Design contract (ADR 0015 — honest by construction):

* With no judge configured (``--judge-url`` / ``--model-path`` absent), this
  module returns ``None``. Callers run every deterministic metric on real
  production code and explicitly mark judge-dependent metrics as ``skipped``
  instead of fabricating scores.
* Requesting a judge-only gate (or ``--require-judge``) without a configured
  judge fails closed.
* External API keys are read only from an explicitly named environment variable
  and never logged or written to reports.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_MISSING_KEY_ERROR = "Judge API key environment variable is unset"
_BAD_BASE_URL_ERROR = "Judge base URL must start with http:// or https://"
_BAD_RESPONSE_ERROR = "Judge response did not contain choices[0].message.content"
_NULL_JUDGE_CALLED_ERROR = "Offline NullDeepEvalLLM must not be invoked"
_BAD_SCHEMA_JSON_ERROR = "Judge output could not be parsed as JSON for schema"
_BAD_BASELINE_OBJECT_ERROR = "Baseline report must be a JSON object"
_NO_EMBEDDINGS_ERROR = "sentence-transformers is required for RAGAS relevancy embeddings"

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


class EvalJudge(Protocol):
    """Minimal synchronous text-generation protocol for evaluation judges."""

    @property
    def name(self) -> str: ...

    def generate(self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024) -> str: ...


@dataclass(frozen=True)
class JudgeConfig:
    """Validated judge configuration derived from CLI flags or environment."""

    mode: str = "none"  # "none" | "openai" | "llama_cpp"
    base_url: str = ""
    model: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    model_path: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 60.0
    embedding_model: str = ""


def strip_thinking_and_fences(raw: str) -> str:
    """Remove ``<think>...</think>`` blocks and optional markdown code fences."""
    cleaned = _THINK_TAG_RE.sub("", raw or "").strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def extract_json_payload(raw: str) -> dict[str, Any]:
    """Extract a JSON object from a judge response (handles fences and prose)."""
    cleaned = strip_thinking_and_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(_BAD_SCHEMA_JSON_ERROR) from None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(_BAD_SCHEMA_JSON_ERROR) from exc
    if not isinstance(parsed, dict):
        raise TypeError(_BAD_SCHEMA_JSON_ERROR)
    return parsed


def _response_text(payload: Any) -> str:
    """Read ``choices[0].message.content`` from a dict or SDK-like response."""
    if isinstance(payload, dict):
        choices = payload.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise ValueError(_BAD_RESPONSE_ERROR)
        message = choices[0].get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise TypeError(_BAD_RESPONSE_ERROR)
        return content
    choices = getattr(payload, "choices", None) or []
    if not choices:
        raise ValueError(_BAD_RESPONSE_ERROR)
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise TypeError(_BAD_RESPONSE_ERROR)
    return content


class OpenAICompatibleJudge:
    """HTTP judge targeting any OpenAI-compatible ``/chat/completions`` server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        timeout_seconds: float = 60.0,
        client: Any = None,
    ) -> None:
        normalized = base_url.rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError(_BAD_BASE_URL_ERROR)
        self._endpoint = (
            normalized
            if normalized.endswith("/chat/completions")
            else f"{normalized}/chat/completions"
        )
        self._model = model
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._client = client

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def generate(self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._client is not None:
            response = self._client.post(
                self._endpoint,
                headers=headers,
                json=body,
                timeout=self._timeout_seconds,
            )
            response.raise_for_status()
            return _response_text(response.json())
        with httpx.Client(timeout=self._timeout_seconds) as client:
            response = client.post(self._endpoint, headers=headers, json=body)
            response.raise_for_status()
            return _response_text(response.json())


class LlamaCppJudge:
    """Local GGUF judge reusing the production ``LlamaCppBackend``."""

    def __init__(self, model_path: str, backend: Any = None) -> None:
        if backend is None:
            from ai_assistant.llm.llama_cpp_backend import LlamaCppBackend

            backend = LlamaCppBackend(model_path=model_path)
        self._model_path = model_path
        self._backend = backend

    @property
    def name(self) -> str:
        return f"llama_cpp:{Path(self._model_path).name}"

    def generate(self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        response = self._backend.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        return strip_thinking_and_fences(_response_text(response))


def add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach shared judge and embedding flags to an eval CLI parser."""
    group = parser.add_argument_group("judge configuration")
    group.add_argument(
        "--judge-url",
        default=os.getenv("AGENT_EVAL_JUDGE_URL", ""),
        help="OpenAI-compatible base URL (or full /chat/completions endpoint).",
    )
    group.add_argument(
        "--judge-model",
        default=os.getenv("AGENT_EVAL_JUDGE_MODEL", ""),
        help="Model identifier sent to --judge-url.",
    )
    group.add_argument(
        "--judge-api-key-env",
        default=os.getenv("AGENT_EVAL_JUDGE_API_KEY_ENV", "OPENAI_API_KEY"),
        help="Environment variable holding the judge bearer token (optional for local servers).",
    )
    group.add_argument(
        "--judge-require-api-key",
        action="store_true",
        help="Fail closed if --judge-api-key-env is unset when using --judge-url.",
    )
    group.add_argument(
        "--model-path",
        default="",
        help="Local GGUF model path to use as judge via LlamaCppBackend.",
    )
    group.add_argument(
        "--judge-timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds for --judge-url.",
    )
    group.add_argument(
        "--embedding-model",
        default=os.getenv("AGENT_EVAL_EMBED_MODEL", ""),
        help="SentenceTransformers model name or path for RAGAS ResponseRelevancy.",
    )
    group.add_argument(
        "--require-judge",
        action="store_true",
        help="Fail closed if no judge backend is configured instead of skipping LLM metrics.",
    )


def build_judge(args: argparse.Namespace) -> EvalJudge | None:
    """Construct the requested judge, returning ``None`` in offline mode."""
    model_path = str(getattr(args, "model_path", "") or "").strip()
    judge_url = str(getattr(args, "judge_url", "") or "").strip()
    if model_path:
        return LlamaCppJudge(model_path=model_path)
    if judge_url:
        model = str(getattr(args, "judge_model", "") or "").strip() or "default"
        key_env = str(getattr(args, "judge_api_key_env", "OPENAI_API_KEY") or "OPENAI_API_KEY")
        api_key = os.getenv(key_env, "").strip()
        if getattr(args, "judge_require_api_key", False) and not api_key:
            msg = f"{_MISSING_KEY_ERROR}: {key_env}"
            raise ValueError(msg)
        return OpenAICompatibleJudge(
            base_url=judge_url,
            model=model,
            api_key=api_key,
            timeout_seconds=float(getattr(args, "judge_timeout", 60.0)),
        )
    return None


def _prompt_to_text(prompt: Any) -> str:
    """Convert a LangChain ``PromptValue`` or plain string to prompt text."""
    to_string = getattr(prompt, "to_string", None)
    if callable(to_string):
        return str(to_string())
    return str(prompt)


def build_null_deepeval_llm() -> Any:
    """Offline ``DeepEvalBaseLLM`` for deterministic metrics that never call an LLM."""
    from deepeval.models import DeepEvalBaseLLM

    class NullDeepEvalLLM(DeepEvalBaseLLM):
        def load_model(self) -> Any:
            return None

        def generate(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(_NULL_JUDGE_CALLED_ERROR)

        async def a_generate(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(_NULL_JUDGE_CALLED_ERROR)

        def get_model_name(self) -> str:
            return "offline-deterministic-no-llm"

    return NullDeepEvalLLM()


def build_deepeval_llm(judge: EvalJudge) -> Any:
    """Adapt an :class:`EvalJudge` to DeepEval's ``DeepEvalBaseLLM`` interface."""
    from deepeval.models import DeepEvalBaseLLM

    class AdapterDeepEvalLLM(DeepEvalBaseLLM):
        def __init__(self) -> None:
            self._judge = judge
            super().__init__(model=judge.name)

        def load_model(self) -> Any:
            return self._judge

        def _invoke(self, prompt: str, schema: Any = None) -> Any:
            effective_prompt = prompt
            if schema is not None:
                json_schema = json.dumps(schema.model_json_schema(), ensure_ascii=False)
                effective_prompt = (
                    f"{prompt}\n\nRespond ONLY with a valid JSON object matching this schema:\n"
                    f"{json_schema}"
                )
            raw = self._judge.generate(effective_prompt)
            if schema is None:
                return raw
            payload = extract_json_payload(raw)
            return schema.model_validate(payload)

        def generate(self, prompt: str, schema: Any = None, **_kwargs: Any) -> Any:
            return self._invoke(prompt, schema=schema)

        async def a_generate(self, prompt: str, schema: Any = None, **_kwargs: Any) -> Any:
            return await asyncio.to_thread(self._invoke, prompt, schema)

        def get_model_name(self) -> str:
            return self._judge.name

    return AdapterDeepEvalLLM()


def build_ragas_llm(judge: EvalJudge) -> Any:
    """Adapt an :class:`EvalJudge` to RAGAS 0.4's ``BaseRagasLLM`` interface."""
    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms.base import BaseRagasLLM

    class AdapterRagasLLM(BaseRagasLLM):
        def __init__(self) -> None:
            super().__init__()
            self._judge = judge

        def generate_text(
            self,
            prompt: Any,
            n: int = 1,
            temperature: float = 0.01,
            stop: list[str] | None = None,
            callbacks: Any = None,
        ) -> Any:
            del stop, callbacks
            prompt_text = _prompt_to_text(prompt)
            count = max(1, int(n))
            generations = [
                Generation(text=self._judge.generate(prompt_text, temperature=float(temperature)))
                for _ in range(count)
            ]
            return LLMResult(generations=[generations])

        async def agenerate_text(
            self,
            prompt: Any,
            n: int = 1,
            temperature: float | None = 0.01,
            stop: list[str] | None = None,
            callbacks: Any = None,
        ) -> Any:
            effective_temp = 0.01 if temperature is None else float(temperature)
            return await asyncio.to_thread(
                self.generate_text, prompt, n, effective_temp, stop, callbacks,
            )

        def is_finished(self, response: Any) -> bool:
            del response
            return True

    return AdapterRagasLLM()


def build_ragas_embeddings(
    model_name: str,
    *,
    encoder: Any = None,
    device: str = "cpu",
) -> Any:
    """Wrap a SentenceTransformers encoder for RAGAS ``ResponseRelevancy``."""
    from ragas.embeddings.base import BaseRagasEmbeddings

    if encoder is None:
        if not model_name.strip():
            raise ValueError(_NO_EMBEDDINGS_ERROR)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(_NO_EMBEDDINGS_ERROR) from exc
        encoder = SentenceTransformer(model_name, device=device)

    class SentenceTransformerRagasEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            vector = encoder.encode([text], normalize_embeddings=True)[0]
            return [float(value) for value in vector]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            vectors = encoder.encode(texts, normalize_embeddings=True)
            return [[float(value) for value in row] for row in vectors]

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    return SentenceTransformerRagasEmbeddings()


def read_baseline(path: str | Path) -> dict[str, Any]:
    """Load a prior JSON eval report, failing closed on invalid input."""
    target = Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(_BAD_BASELINE_OBJECT_ERROR)
    return payload


def baseline_failures(
    report: dict[str, Any],
    baseline: dict[str, Any],
    metric_keys: tuple[str, ...],
    tolerance: float,
) -> list[str]:
    """Return human-readable regression messages for drops beyond ``tolerance``."""
    failures: list[str] = []
    for key in metric_keys:
        current = report.get(key)
        previous = baseline.get(key)
        if not isinstance(current, (int, float)) or not isinstance(previous, (int, float)):
            continue
        drop = float(previous) - float(current)
        if drop - tolerance > 1e-9:
            failures.append(
                f"{key}={float(current):.4f} is {drop:.4f} below baseline "
                f"{float(previous):.4f} (tolerance {tolerance:.4f})"
            )
    return failures

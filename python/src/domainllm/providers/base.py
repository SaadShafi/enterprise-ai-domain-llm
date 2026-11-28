"""LLM providers behind one port (Adapter pattern)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Protocol

import httpx

from domainllm.dataset.builder import SYSTEM_PROMPT, Example


class LlmProvider(Protocol):
    name: str

    def generate(self, question: str) -> str: ...


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class RetrievalBaselineProvider:
    """Offline baseline: answer with the closest known question's answer (token overlap)."""

    name = "retrieval-baseline"

    def __init__(self, examples: Sequence[Example], min_overlap: float = 0.3) -> None:
        self._examples = list(examples)
        self._min_overlap = min_overlap

    def generate(self, question: str) -> str:
        q = _tokens(question)
        best, best_score = None, 0.0
        for ex in self._examples:
            k = _tokens(ex.question)
            score = len(q & k) / len(q | k) if q | k else 0.0
            if score > best_score:
                best, best_score = ex, score
        if best is None or best_score < self._min_overlap:
            return "I'm sorry, I don't know. Please contact the helpline."
        return best.answer


class OpenAICompatibleProvider:
    """Any OpenAI-compatible chat endpoint: vLLM, Ollama, LM Studio or a hosted API."""

    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def generate(self, question: str) -> str:
        response = self._client.post(
            "/v1/chat/completions",
            headers=self._headers,
            json={
                "model": self._model,
                "temperature": 0.1,
                "max_tokens": 300,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
            },
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"]).strip()


def provider_from_env(examples: Sequence[Example]) -> LlmProvider:
    base_url = os.environ.get("ML_LLM_BASE_URL")
    if base_url:
        return OpenAICompatibleProvider(
            base_url,
            os.environ.get("ML_LLM_MODEL", "local-model"),
            os.environ.get("ML_LLM_API_KEY", ""),
        )
    return RetrievalBaselineProvider(examples)

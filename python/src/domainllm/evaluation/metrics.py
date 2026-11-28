"""Text-generation metrics: exact match, token F1, ROUGE-L, refusal rate."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from domainllm.dataset.builder import Example
from domainllm.providers.base import LlmProvider

REFUSAL = re.compile(r"(?i)\b(i don't know|i do not know|cannot help|can't help)\b")


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def exact_match(pred: str, ref: str) -> float:
    return float(_words(pred) == _words(ref))


def token_f1(pred: str, ref: str) -> float:
    p, r = _words(pred), _words(ref)
    common = sum((Counter(p) & Counter(r)).values())
    if not p or not r or common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def rouge_l(pred: str, ref: str) -> float:
    p, r = _words(pred), _words(ref)
    if not p or not r:
        return 0.0
    dp = [[0] * (len(r) + 1) for _ in range(len(p) + 1)]
    for i, pw in enumerate(p, 1):
        for j, rw in enumerate(r, 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if pw == rw else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    precision, recall = lcs / len(p), lcs / len(r)
    return 0.0 if lcs == 0 else 2 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class EvalReport:
    provider: str
    n: int
    exact_match: float
    token_f1: float
    rouge_l: float
    refusal_rate: float


def evaluate(provider: LlmProvider, examples: Sequence[Example]) -> EvalReport:
    if not examples:
        raise ValueError("no evaluation examples")
    preds = [provider.generate(ex.question) for ex in examples]
    n = len(examples)
    return EvalReport(
        provider=provider.name,
        n=n,
        exact_match=round(
            sum(exact_match(p, e.answer) for p, e in zip(preds, examples, strict=True)) / n, 4
        ),
        token_f1=round(
            sum(token_f1(p, e.answer) for p, e in zip(preds, examples, strict=True)) / n, 4
        ),
        rouge_l=round(
            sum(rouge_l(p, e.answer) for p, e in zip(preds, examples, strict=True)) / n, 4
        ),
        refusal_rate=round(sum(bool(REFUSAL.search(p)) for p in preds) / n, 4),
    )

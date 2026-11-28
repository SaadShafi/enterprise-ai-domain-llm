"""Assistant endpoints."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from domainllm.dataset.builder import Example, build, load_jsonl, scrub_pii
from domainllm.evaluation.metrics import evaluate
from domainllm.providers.base import LlmProvider, RetrievalBaselineProvider, provider_from_env


@lru_cache(maxsize=1)
def splits() -> tuple[list[Example], list[Example]]:
    train, val, _ = build(load_jsonl())
    return train, val


@lru_cache(maxsize=1)
def provider() -> LlmProvider:
    train, val = splits()
    return provider_from_env(train + val)


class ChatIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=1_000)


class ChatOut(BaseModel):
    answer: str
    provider: str


def build_router() -> APIRouter:
    router = APIRouter(prefix="/v1")

    @router.post("/chat", response_model=ChatOut)
    def chat(body: ChatIn) -> ChatOut:
        active = provider()
        return ChatOut(answer=active.generate(scrub_pii(body.question)), provider=active.name)

    @router.get("/evaluation")
    def evaluation() -> dict[str, object]:
        train, val = splits()
        baseline = evaluate(RetrievalBaselineProvider(train), val)
        active = evaluate(provider(), val)
        return {"baseline": asdict(baseline), "active": asdict(active)}

    return router

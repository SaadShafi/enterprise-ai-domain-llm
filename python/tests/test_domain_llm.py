from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from domainllm.adapters.api.app import create_app
from domainllm.config import Settings
from domainllm.dataset.builder import (
    Example,
    build,
    jaccard,
    load_jsonl,
    luhn_valid,
    scrub_pii,
    write_chat_jsonl,
)
from domainllm.evaluation.metrics import evaluate, exact_match, rouge_l, token_f1
from domainllm.providers.base import (
    OpenAICompatibleProvider,
    RetrievalBaselineProvider,
    provider_from_env,
)
from domainllm.train.sft import LoraConfig

TOKEN = "l" * 40


def test_pii_scrubbing() -> None:
    text = "mail me at a.b@x.com or 0300-1234567, CNIC 42101-1234567-1, card 4111 1111 1111 1111"
    out = scrub_pii(text)
    assert "[EMAIL]" in out and "[PHONE]" in out and "[CNIC]" in out and "[CARD]" in out
    assert luhn_valid("4111111111111111") and not luhn_valid("4111111111111112")
    assert scrub_pii("order 12345678901234") == "order 12345678901234"


def test_build_dedupes_scrubs_and_splits(tmp_path: Path) -> None:
    examples = load_jsonl()
    train, val, report = build(examples)
    assert report.duplicates_removed >= 2
    assert report.pii_scrubbed >= 1
    assert (
        report.train + report.validation + report.duplicates_removed + report.filtered_low_quality
        == report.read
    )
    assert not {e.question for e in train} & {e.question for e in val}
    assert build(examples)[1] == val  # deterministic split
    out = tmp_path / "train.jsonl"
    write_chat_jsonl(train, out)
    assert out.read_text().count("\n") == len(train)
    assert jaccard("a b c d", "a b c d") == 1.0


def test_low_quality_filtered() -> None:
    _, _, report = build([Example("hi", "ok")])
    assert report.filtered_low_quality == 1


def test_metrics() -> None:
    assert exact_match("The Answer", "the answer") == 1.0
    assert token_f1("block the card now", "block the card") == pytest.approx(6 / 7)
    assert rouge_l("a b c d", "a c d") == pytest.approx(2 * (3 / 4) * 1 / (3 / 4 + 1))
    assert token_f1("", "x") == 0.0 and rouge_l("", "x") == 0.0


def test_baseline_beats_nothing_and_refuses_unknown() -> None:
    train = build(load_jsonl())[0]
    baseline = RetrievalBaselineProvider(train)
    assert "don't know" in baseline.generate("what is the capital of mars")
    report = evaluate(baseline, train)
    assert report.token_f1 > 0.9
    with pytest.raises(ValueError):
        evaluate(baseline, [])


def test_openai_compatible_provider_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer k"
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hello "}}]})

    client = httpx.Client(base_url="http://llm", transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider("http://llm", "m", api_key="k", client=client)
    assert provider.generate("hi") == "Hello"


def test_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ML_LLM_BASE_URL", raising=False)
    assert provider_from_env([]).name == "retrieval-baseline"
    monkeypatch.setenv("ML_LLM_BASE_URL", "http://localhost:8001")
    assert provider_from_env([]).name == "openai-compatible"


def test_lora_config_validation() -> None:
    LoraConfig().validate()
    with pytest.raises(ValueError):
        LoraConfig(rank=0).validate()
    with pytest.raises(ValueError):
        LoraConfig(epochs=0).validate()


def test_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ML_LLM_BASE_URL", raising=False)
    client = TestClient(create_app(Settings(environment="test", service_token=SecretStr(TOKEN))))
    h = {"X-Service-Token": TOKEN}
    answer = client.post("/v1/chat", json={"question": "how can I block my debit card"}, headers=h)
    assert "Block" in answer.json()["answer"]
    report = client.get("/v1/evaluation", headers=h).json()
    assert report["baseline"]["n"] >= 1

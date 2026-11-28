# Fine-tuned Domain LLM

[![Java CI](https://github.com/SaadShafi/enterprise-ai-domain-llm/actions/workflows/java-ci.yml/badge.svg)](https://github.com/SaadShafi/enterprise-ai-domain-llm/actions/workflows/java-ci.yml) [![Python CI](https://github.com/SaadShafi/enterprise-ai-domain-llm/actions/workflows/python-ci.yml/badge.svg)](https://github.com/SaadShafi/enterprise-ai-domain-llm/actions/workflows/python-ci.yml) [![CodeQL](https://github.com/SaadShafi/enterprise-ai-domain-llm/actions/workflows/codeql.yml/badge.svg)](https://github.com/SaadShafi/enterprise-ai-domain-llm/actions/workflows/codeql.yml) ![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Java](https://img.shields.io/badge/Java-21-orange) ![Python](https://img.shields.io/badge/Python-3.12-blue)

> **Project 9 of 16** in [**Enterprise AI Lab**](https://github.com/SaadShafi/enterprise-ai-lab): open-source, production-grade AI in Java + Python.
> Category: **LLM** - Lead language: **Python**

LoRA/QLoRA fine-tuning of an open model for a banking/support domain, with before-and-after evaluation.

## What's implemented

- **Instruction-dataset builder** (`dataset/builder.py`): loads FAQ / support pairs (JSONL), **scrubs PII** (emails, phone numbers, CNICs, Luhn-valid card numbers), removes exact and **near duplicates** (Jaccard similarity on word shingles), applies quality filters, makes a **deterministic hash-based train/validation split**, and writes chat-format JSONL ready for supervised fine-tuning
- **Bundled banking FAQ corpus** (`data/faq.jsonl`) for demos and tests
- **LoRA / QLoRA fine-tuning recipe** (`train/sft.py`): Hugging Face TRL `SFTTrainer` with PEFT LoRA and 4-bit loading. It is an optional `train` dependency group because it needs a GPU (`uv sync --group train`)
- **Evaluation harness** (`evaluation/`): exact match, token F1, ROUGE-L (LCS) and a refusal rate, comparing any two providers on the validation split ("before vs after fine-tuning")
- **Provider abstraction** (Adapter pattern):
  - `OpenAICompatibleProvider`: works with vLLM, Ollama, LM Studio or any hosted OpenAI-compatible endpoint (`ML_LLM_BASE_URL`, `ML_LLM_API_KEY`, `ML_LLM_MODEL`)
  - `RetrievalBaselineProvider`: an offline nearest-question baseline that the fine-tuned model must beat
- **Java assistant client**: a safe prompt builder (system prompt isolated from user input, length limits, control-character stripping) and an OpenAI-compatible chat client with timeouts

## API

| Method | Path | Service | Purpose |
| --- | --- | --- | --- |
| POST | `/v1/chat` | Python | Answer a question with the configured provider (PII scrubbed first) |
| GET | `/v1/evaluation` | Python | Evaluate the active provider against the baseline |
| POST | `/api/v1/assistant/ask` | Java | Enterprise entry point to the assistant |


## Architecture

```mermaid
flowchart LR
    client["Client / upstream system"] -->|HTTPS + OAuth2 JWT| api
    subgraph java["Java 21 - Spring Boot (hexagonal)"]
        api["REST adapter<br/>/api/v1/completions"] --> uc["Use case<br/>CompletionService"]
        uc --> policy["RiskPolicy<br/>(domain)"]
        uc --> audit["Audit adapter<br/>(masked)"]
        uc --> mlc["ML client adapter<br/>circuit breaker"]
    end
    subgraph py["Python 3.12 - FastAPI (clean architecture)"]
        ep["/v1/predict<br/>service token"] --> svc["PredictionService"] --> strat["ModelStrategy<br/>baseline, then trained model"]
    end
    mlc -->|REST, X-Service-Token| ep
```

| | Java (enterprise) | Python (AI) |
| --- | --- | --- |
| Role | Spring AI client app using an OpenAI-compatible API | LoRA / QLoRA fine-tuning (Llama / Mistral / Qwen family)<br/>Instruction dataset building<br/>Evaluation before and after |
| Framework | Spring Boot 3, Java 21 | FastAPI, Python 3.12 |
| Architecture | Hexagonal (ports and adapters), enforced by ArchUnit | Clean architecture |

**Target stack:** Hugging Face TRL + PEFT, bitsandbytes, vLLM, MLflow / W&B, lm-evaluation-harness

**Design patterns:** Template Method (training recipe), Adapter (OpenAI-compatible endpoint), Strategy (decoding settings)

**System design:** Training on a rented GPU; serving through vLLM with batching; model card with benchmark scores.

**Big data:** Not needed.

## Quick start

```bash
git clone https://github.com/SaadShafi/enterprise-ai-domain-llm.git && cd enterprise-ai-domain-llm

# Python model service
cd python && uv sync && uv run pytest
ML_ENVIRONMENT=dev uv run uvicorn domainllm.main:app --reload   # http://localhost:8000/docs

# Java enterprise service (new terminal)
cd java && ./gradlew test bootRun                                  # http://localhost:8080

# Or the whole stack
cp .env.example .env && docker compose up --build
```

## Security

Security is a prerequisite here, not an afterthought:

- OAuth2/OIDC JWT with the `ai.analyze` scope, deny-by-default authorisation
- Validation at every boundary, request size limits, no internal errors leaked
- Service-to-service token (constant-time check); the service refuses to start without secrets outside dev
- Fail-safe circuit breaker: a model outage routes cases to manual review, never auto-approves
- Masked identifiers in the audit trail; non-root, minimal container images
- CodeQL, Dependabot, dependency review and pip-audit on every change

Project focus: Training-data provenance; PII removal; Base-model license compliance.
See the [threat model](docs/security/threat-model.md) and [SECURITY.md](SECURITY.md).

## Tutorial

A step-by-step tutorial lives in [`docs/`](docs/index.md) (MkDocs Material):
[setup](docs/tutorial/01-setup.md) - [architecture](docs/tutorial/02-architecture.md) -
[Python service](docs/tutorial/03-python-model-service.md) - [Java service](docs/tutorial/04-java-service.md) -
[security](docs/tutorial/05-security.md) - [deploy and extend](docs/tutorial/06-deploy-and-extend.md)

```bash
pip install mkdocs-material && mkdocs serve   # http://localhost:8000
```

## Repository layout

```text
java/      Spring Boot service (domain, application, adapter, config)
python/    FastAPI model service (domain, application, adapters)
docs/      Tutorial, system design, ADRs, threat model, model card, roadmap
.github/   CI (Java, Python, CodeQL, docs, dependency review), Dependabot, templates
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[Apache License 2.0](LICENSE). Built by [Muhammad Saad Shafi](https://saadshafi.com) as part of [Enterprise AI Lab](https://github.com/SaadShafi/enterprise-ai-lab).

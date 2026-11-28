# Fine-tuned Domain LLM

**Project 9 of 16 in [Enterprise AI Lab](https://github.com/SaadShafi/enterprise-ai-lab)** - LLM - lead language: **Python**

LoRA/QLoRA fine-tuning of an open model for a banking/support domain, with before-and-after evaluation.

## What you will build

**Java**

- Spring AI client app using an OpenAI-compatible API

**Python**

- LoRA / QLoRA fine-tuning (Llama / Mistral / Qwen family)
- Instruction dataset building
- Evaluation before and after

## Architecture at a glance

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

Start with the [tutorial](tutorial/01-setup.md).

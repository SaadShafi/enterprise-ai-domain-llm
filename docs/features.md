# Features and API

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

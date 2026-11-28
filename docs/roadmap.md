# Next steps: Fine-tuned Domain LLM

The core of this project is implemented and tested (see [Features and API](features.md)).
These are the production upgrades planned next:

- [ ] Train on the full public dataset (Public banking FAQ / customer-support datasets) and publish metrics in the model card
- [ ] Target architecture at scale: Training on a rented GPU; serving through vLLM with batching; model card with benchmark scores.
- [ ] Observability: OpenTelemetry traces, Grafana dashboards, load-test results
- [ ] Hardening: rate limiting, signed model artifacts, SBOM and signed releases
- [ ] Demo video and a hosted live demo

## Target stack

- Hugging Face TRL + PEFT
- bitsandbytes
- vLLM
- MLflow / W&B
- lm-evaluation-harness

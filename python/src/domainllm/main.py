"""ASGI entry point: `uvicorn domainllm.main:app`."""

from domainllm.adapters.api.app import create_app

app = create_app()

"""Chooses the model strategy served by /v1/predict."""

from domainllm.adapters.strategies.baseline import BaselineStrategy
from domainllm.domain.ports import ModelStrategy


def build_strategy() -> ModelStrategy:
    return BaselineStrategy()

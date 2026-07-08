"""Vultr Serverless Inference configuration shared by forecasting bots."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forecasting_tools.ai_models.general_llm import GeneralLlm

VULTR_API_BASE = os.getenv("VULTR_INFERENCE_API_BASE", "https://api.vultrinference.com/v1")
VULTR_API_KEY_ENV = "VULTR_SERVERLESS_INFERENCE_API_KEY"

# Model IDs from https://api.vultrinference.com/v1/models (override via env vars).
VULTR_MODEL_PRIMARY = os.getenv("VULTR_MODEL_PRIMARY", "llama-3.3-70b-instruct-fp8")
VULTR_MODEL_SECONDARY = os.getenv("VULTR_MODEL_SECONDARY", "deepseek-r1-distill-llama-70b")
VULTR_MODEL_PARSER = os.getenv("VULTR_MODEL_PARSER", "qwen2.5-32b-instruct")
VULTR_MODEL_RESEARCH = os.getenv("VULTR_MODEL_RESEARCH", "llama-3.3-70b-instruct-fp8")
VULTR_MODEL_RESEARCH_ALT = os.getenv("VULTR_MODEL_RESEARCH_ALT", "deepseek-r1-distill-qwen-32b")

VULTR_FORECAST_MODELS = [
    VULTR_MODEL_PRIMARY,
    VULTR_MODEL_SECONDARY,
]


def get_vultr_api_key() -> str | None:
    return os.getenv(VULTR_API_KEY_ENV)


def vultr_llm(model_id: str, temperature: float = 0.3) -> "GeneralLlm":
    from forecasting_tools.ai_models.general_llm import GeneralLlm

    api_key = get_vultr_api_key()
    if not api_key:
        raise ValueError(f"{VULTR_API_KEY_ENV} is not set.")

    # LiteLLM routes custom OpenAI-compatible hosts via hosted_vllm/ + base_url.
    return GeneralLlm(
        model=f"hosted_vllm/{model_id}",
        base_url=VULTR_API_BASE,
        api_key=api_key,
        temperature=temperature,
        timeout=120,
    )

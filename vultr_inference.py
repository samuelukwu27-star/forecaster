"""Vultr Serverless Inference configuration shared by forecasting bots."""

from __future__ import annotations

import os
from typing import Any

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


class VultrGeneralLlm(GeneralLlm):
    """GeneralLlm that calls Vultr's OpenAI-compatible API directly."""

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str,
        temperature: float = 0.3,
        timeout: float = 120,
        allowed_tries: int = 3,
    ) -> None:
        self._vultr_model_id = model_id
        self._vultr_api_key = api_key
        super().__init__(
            model=f"vultr/{model_id}",
            temperature=temperature,
            timeout=timeout,
            allowed_tries=allowed_tries,
        )

    async def _mockable_direct_call_to_model(self, prompt: Any):
        from openai import AsyncOpenAI

        from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

        messages = self.model_input_to_message(prompt)
        client = AsyncOpenAI(base_url=VULTR_API_BASE, api_key=self._vultr_api_key)

        response = await client.chat.completions.create(
            model=self._vultr_model_id,
            messages=messages,
            temperature=self.litellm_kwargs.get("temperature"),
            timeout=self.litellm_kwargs.get("timeout", 120),
        )
        answer = response.choices[0].message.content
        if not answer:
            raise RuntimeError(f"Vultr model {self._vultr_model_id} returned an empty response")

        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0

        return TextTokenCostResponse(
            data=answer,
            prompt_tokens_used=prompt_tokens,
            completion_tokens_used=completion_tokens,
            total_tokens_used=total_tokens,
            model=self.model,
            cost=0.0,
        )


def vultr_llm(model_id: str, temperature: float = 0.3) -> VultrGeneralLlm:
    api_key = get_vultr_api_key()
    if not api_key:
        raise ValueError(f"{VULTR_API_KEY_ENV} is not set.")

    return VultrGeneralLlm(
        model_id=model_id,
        api_key=api_key,
        temperature=temperature,
        timeout=120,
    )

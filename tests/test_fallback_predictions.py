import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import BinaryQuestion, samcodes


class DummyBot(samcodes):
    def __init__(self):
        self._concurrency_limiter = asyncio.Semaphore(1)
        self._active_tournament = ""
        self._drop_counts = {}
        self._drop_counts_by_model = {"gpt": {}, "claude": {}}
        self.fat_tails_enabled = False
        self.tail_fatten_factor = 1.15
        self.extremize_enabled = False
        self.extremize_k_binary = 1.0
        self.extremize_k_mc = 1.0

    async def _run_binary_role(self, question, research, model_tag, role):
        raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_make_prediction_falls_back_when_all_forecasters_fail():
    bot = DummyBot()
    question = BinaryQuestion(question_text="Will this work?", resolution_criteria="Yes")

    pred = await bot._make_prediction(question, "research")

    assert pred.prediction_value == 0.5
    assert "fallback" in pred.reasoning.lower()

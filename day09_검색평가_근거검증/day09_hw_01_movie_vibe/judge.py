"""DeepEval 에 넘기는 판사 모델(solar-pro-4)입니다."""

import asyncio
import os
import time
from pathlib import Path

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from langchain_upstage import ChatUpstage

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # 사용 통계를 밖으로 보내지 않습니다

for parent in Path(__file__).resolve().parents:
    load_dotenv(parent / ".env")

WAITS = [5, 10, 20, 40]  # 호출 제한(429)에 걸렸을 때 차례로 기다릴 초


class SolarJudge(DeepEvalBaseLLM):
    """판정 JSON 이 깨지면 solar-mini-4-5 로 다시 묻고, 429 면 기다렸다 다시 보냅니다."""

    def __init__(self):
        self.llm = ChatUpstage(model="solar-pro-4", temperature=0)
        self.fallback = ChatUpstage(model="solar-mini-4-5", temperature=0)

    def load_model(self):
        return self.llm

    def get_model_name(self):
        return "solar-pro-4"

    def _attempts(self, schema):
        """(호출할 것, 결과에서 값을 꺼내는 함수) 를 시도할 순서대로 돌려줍니다."""
        if schema is None:
            return [(self.llm, lambda out: out.content)]
        return [
            (llm.with_structured_output(schema, include_raw=True), lambda out: out["parsed"])
            for llm in [self.llm] + [self.fallback] * 3
        ]

    def generate(self, prompt, schema=None):
        for runnable, read in self._attempts(schema):
            for wait in WAITS + [None]:
                try:
                    value = read(runnable.invoke(prompt))
                    break
                except Exception as error:
                    if wait is None or "429" not in str(error):
                        raise
                    time.sleep(wait)
            if value is not None:
                return value
        raise ValueError("판사 모델이 JSON 형식으로 답하지 못했습니다")

    async def a_generate(self, prompt, schema=None):
        for runnable, read in self._attempts(schema):
            for wait in WAITS + [None]:
                try:
                    value = read(await runnable.ainvoke(prompt))
                    break
                except Exception as error:
                    if wait is None or "429" not in str(error):
                        raise
                    await asyncio.sleep(wait)
            if value is not None:
                return value
        raise ValueError("판사 모델이 JSON 형식으로 답하지 못했습니다")

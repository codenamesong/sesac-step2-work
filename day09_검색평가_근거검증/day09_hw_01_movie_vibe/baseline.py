"""골든셋에 RAG 로 답하게 하고 6지표를 판사 모델로 재서 outputs/ 에 저장합니다."""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

# 판정이 몰리면 기본 제한 시간을 넘겨 문항이 빠지므로 늘립니다. deepeval 을 import 하기 전에 정해야 합니다
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

import pandas as pd
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    JevEval,
)
from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate
from deepeval.metrics.contextual_precision import ContextualPrecisionTemplate
from deepeval.metrics.contextual_recall import ContextualRecallTemplate
from deepeval.metrics.contextual_relevancy import ContextualRelevancyTemplate
from deepeval.metrics.faithfulness import FaithfulnessTemplate
from deepeval.metrics.jev_eval import Noul
from deepeval.models import TypeSafeModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from answer import NO_ANSWER, rag_answer
from judge import SolarJudge

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
GOLDEN_PATH = OUTPUT_DIR / "golden_set.json"
ANSWERS_PATH = OUTPUT_DIR / "baseline_answers.json"
SCORES_PATH = OUTPUT_DIR / "baseline_judge.json"
SUMMARY_PATH = OUTPUT_DIR / "baseline_summary.csv"
JEV_SCORES_PATH = OUTPUT_DIR / "baseline_jev.json"
JEV_SUMMARY_PATH = OUTPUT_DIR / "baseline_jev_summary.csv"

METRIC_NAMES = [
    "Faithfulness",
    "Answer Relevancy",
    "Answer Correctness",
    "Context Precision",
    "Context Recall",
    "Context Relevancy",
]
KOREAN_NOTE = (
    "\n\nIMPORTANT: Write every 'reason' value in Korean. "
    "Keep JSON keys and verdict values in English."
)
REASON_PROMPT = """아래는 RAG 평가 지표 하나의 계산 결과입니다.
점수가 왜 이 값인지 한국어 한두 문장으로 설명합니다. 점수 숫자는 그대로 쓰고 영어 문장은 쓰지 않습니다.
감점된 항목이 있으면 무엇이 문제였는지 구체적으로 적습니다.
contradictions 는 감점된 주장의 이유 목록입니다. (Ambiguous) 는 검색된 문서로 확인되지 않는 주장이고,
그 뒤가 None 이면 이유가 따로 없는 것입니다. 검색된 문서는 "1번 문서"처럼 순위 번호로 부릅니다.

{facts}

JSON 으로만 답합니다. 키 이름은 reason 입니다."""
CORRECTNESS_STEPS = [
    "actual_output 의 사실이 expected_output 의 사실과 맞는지 비교한다.",
    "expected_output 의 핵심 사실(제목, 이름, 숫자)이 actual_output 에 빠졌으면 감점한다.",
    "expected_output 과 다른 사실이 있으면 크게 감점한다.",
    "판정 이유(reason)는 한국어로 쓴다.",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def make_answers():
    """골든셋에 RAG 로 답합니다. 저장한 답이 있으면 그대로 씁니다."""
    if ANSWERS_PATH.exists():
        return read_json(ANSWERS_PATH)
    rows = []
    for golden in read_json(GOLDEN_PATH):
        result = rag_answer(golden["input"])
        retrieved = [
            {"id": doc.metadata["id"], "title": doc.metadata["title"], "text": doc.page_content}
            for doc in result["documents"]
        ]
        rows.append({**golden, "answer": result["answer"], "retrieved": retrieved})
    write_json(ANSWERS_PATH, rows)
    return rows


def korean(template):
    """판정 이유를 한국어로 쓰게 지시를 덧붙입니다. 점수 계산은 그대로입니다."""

    class KoreanTemplate(template):
        @staticmethod
        def generate_verdicts(**kwargs):
            return template.generate_verdicts(**kwargs) + KOREAN_NOTE

        @staticmethod
        def generate_reason(**kwargs):
            # 원래 프롬프트에 지시를 덧붙이면 영어로 답해서, 프롬프트를 통째로 한국어로 바꿉니다
            facts = "\n".join(
                f"- {key}: {value}"
                for key, value in kwargs.items()
                if key not in ("multimodal", "strict", "content_type")
            )
            return REASON_PROMPT.format(facts=facts)

    return KoreanTemplate


def make_metrics(judge):
    pairs = [
        (FaithfulnessMetric, FaithfulnessTemplate, {"penalize_ambiguous_claims": True}),
        (AnswerRelevancyMetric, AnswerRelevancyTemplate, {}),
        (ContextualPrecisionMetric, ContextualPrecisionTemplate, {}),
        (ContextualRecallMetric, ContextualRecallTemplate, {}),
        (ContextualRelevancyMetric, ContextualRelevancyTemplate, {}),
    ]
    metrics = [
        metric(model=judge, evaluation_template=korean(template), **extra)
        for metric, template, extra in pairs
    ]
    metrics.append(
        GEval(
            name="Answer Correctness",
            model=judge,
            evaluation_steps=CORRECTNESS_STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
        )
    )
    return metrics


def make_jev_metrics():
    """판사 LLM 대신 Jev 로 재는 6지표입니다. 5개는 system_one 모드, Answer Correctness 는 JevEval 입니다."""
    jev = TypeSafeModel(
        model="jev",
        api_key=os.getenv("TIMELY_API_KEY"),
        base_url="https://api.timelyrouter.ai",
    )
    classes = [
        FaithfulnessMetric,
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
    ]
    metrics = [metric(eval_mode="system_one", system_one_model=jev) for metric in classes]
    metrics.append(
        JevEval(
            name="Answer Correctness",
            system_one_model=jev,
            questions=[Noul("actual_output 은 expected_output 과 같은 사실을 말한다.")],
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        )
    )
    return metrics


def score_answers(rows, metrics, path, concurrency):
    """문서 안 문항의 6지표를 잽니다. 6칸이 모두 채워진 문항은 저장한 점수를 그대로 씁니다."""
    scores = read_json(path) if path.exists() else []
    filled = Counter(s["no"] for s in scores if s["score"] is not None)
    todo = [r for r in rows if r["type"] != "문서 밖" and filled[r["no"]] < len(METRIC_NAMES)]
    if not todo:
        return scores

    # 한 번에 다 보내면 뒤 문항이 시간 초과로 빠지므로 6문항씩 재고, 그때마다 저장합니다
    for start in range(0, len(todo), 6):
        batch = todo[start : start + 6]
        cases = [
            LLMTestCase(
                name=str(row["no"]),
                input=row["input"],
                # 근거 번호 [1] 은 판사가 사실 주장으로 세지 않게 뺍니다
                actual_output=re.sub(r"\s*\[\d+\]", "", row["answer"]),
                expected_output=row["expected_output"],
                retrieval_context=[movie["text"] for movie in row["retrieved"]],
            )
            for row in batch
        ]
        result = evaluate(
            cases,
            metrics,
            async_config=AsyncConfig(max_concurrent=concurrency),
            display_config=DisplayConfig(print_results=False, show_indicator=False),
            error_config=ErrorConfig(ignore_errors=True),
            cache_config=CacheConfig(write_cache=False),  # Windows 에서 결과 캐시가 오류를 냅니다
        )
        done = {int(test.name) for test in result.test_results}
        scores = [s for s in scores if s["no"] not in done]
        for test in result.test_results:
            for data in test.metrics_data:
                name = re.sub(r" \[(GEval|JevEval)\]$", "", data.name).replace("Contextual", "Context")
                scores.append(
                    {
                        "no": int(test.name),
                        "metric": name,
                        "score": data.score,
                        "reason": data.reason or data.error,
                        "verdicts": data.verbose_logs,
                    }
                )
        scores.sort(key=lambda s: (s["no"], METRIC_NAMES.index(s["metric"])))
        write_json(path, scores)
    return scores


def judge_answers(rows):
    return score_answers(rows, make_metrics(SolarJudge()), SCORES_PATH, 3)


def jev_answers(rows):
    """Jev 요청 한도로 점수가 빈 문항은 잠시 쉬었다가 그 문항만 다시 잽니다(모두 3번까지)."""
    metrics = make_jev_metrics()
    for attempt in range(3):
        scores = score_answers(rows, metrics, JEV_SCORES_PATH, 5)  # DeepEval 과 Jev 는 동시에 5개까지
        if all(s["score"] is not None for s in scores) and len({s["no"] for s in scores}) == 47:
            break
        time.sleep(30)
    return scores


def summarize(rows, scores, summary_path=SUMMARY_PATH):
    table = pd.DataFrame(scores)
    table["score"] = pd.to_numeric(table["score"], errors="coerce")  # 실패한 칸은 평균에서 빠집니다
    table["type"] = table["no"].map({row["no"]: row["type"] for row in rows})
    by_type = table.pivot_table(index="type", columns="metric", values="score")[METRIC_NAMES]
    by_type.loc["전체"] = table.groupby("metric")["score"].mean()[METRIC_NAMES]
    by_type.round(3).to_csv(summary_path, encoding="utf-8-sig")

    print(f"답을 만든 문항 수: {len(rows)}")
    print(by_type.round(2).T.to_string())
    for row in rows:
        if row["type"] == "문서 밖":
            print(f"문서 밖 {row['no']}번 확인 불가로 답함: {row['answer'].strip() == NO_ANSWER}")
    expected = sum(row["type"] != "문서 밖" for row in rows) * len(METRIC_NAMES)
    print(f"점수가 없는 칸: {expected - int(table['score'].notna().sum())}칸 / {expected}칸")


if __name__ == "__main__":
    answer_rows = make_answers()
    if "jev" in sys.argv[1:]:
        summarize(answer_rows, jev_answers(answer_rows), JEV_SUMMARY_PATH)
    else:
        summarize(answer_rows, judge_answers(answer_rows))

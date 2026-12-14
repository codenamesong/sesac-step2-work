"""6단계: 질문에서 조건을 뽑아 영화를 찾고, 찾은 영화만 근거로 추천 답을 만듭니다.

이 폴더에서 실행합니다: uv run python step6_recommend.py
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field

from step3_documents import load_documents
from step5_search import search

OUTPUT_PATH = Path("outputs/step6_recommend_results.json")

# 모델이 저장된 영화에 있는 장르 이름만 고르게 합니다.
GENRES = tuple(sorted({g for doc in load_documents() for g in doc.metadata["genres"]}))


class Condition(BaseModel):
    """영화 질문에서 뽑은 검색어와 조건"""

    query: str = Field(description="장르, 개봉 시기, 평점 말을 뺀 이야기 내용. 남는 내용이 없으면 질문 그대로")
    genres: list[Literal[GENRES]] = Field(
        default_factory=list,
        description="질문에 장르 이름이 직접 나온 경우만. 이야기 내용으로 추측하지 말고, 없으면 빈 목록",
    )
    months: list[int] = Field(
        default_factory=list,
        description="개봉 월 목록. 봄=3,4,5 여름=6,7,8 가을=9,10,11 겨울=12,1,2. 질문에 시기가 없으면 빈 목록",
    )
    min_rating: Optional[float] = Field(default=None, description="평점 하한. 질문에 없으면 null")


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "너는 2026년 개봉 영화를 추천한다. 아래 목록의 {count}편은 모두 질문의 조건에 맞는 "
            "영화이니 조건을 다시 판단하거나 제외하지 말고, 번호 순서대로 {count}편을 모두 같은 "
            "형식으로 추천한다. 영화마다 **제목**을 굵게 쓰고 줄거리에 근거한 추천 이유를 1~2문장으로 "
            "쓴다. 목록에 없는 영화나 줄거리에 없는 내용은 쓰지 않는다.\n\n영화 목록:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


@cache  # 처음 한 번만 만들고, 다음부터는 같은 것을 돌려줍니다
def get_model():
    load_dotenv()
    return ChatUpstage(model="solar-mini-4-5", temperature=0)


def extract_condition(question):
    return get_model().with_structured_output(Condition).invoke(question)


def make_filter(condition):
    """뽑은 조건을 Chroma 필터로 바꿉니다. 조건이 없으면 None 입니다."""
    filters = []
    genres = [{"genres": {"$contains": g}} for g in condition.genres]
    if genres:
        filters.append(genres[0] if len(genres) == 1 else {"$or": genres})
    if condition.months:
        filters.append({"release_month": {"$in": condition.months}})
    if condition.min_rating is not None:
        filters.append({"rating": {"$gte": condition.min_rating}})

    # $and 는 조건이 2개 이상일 때만 쓸 수 있습니다.
    if not filters:
        return None
    return filters[0] if len(filters) == 1 else {"$and": filters}


def make_context(results):
    blocks = []
    for number, (doc, _) in enumerate(results, 1):
        m = doc.metadata
        blocks.append(
            f"{number}. 제목: {m['title']}\n"
            f"개봉일: {m['release_date']}\n"
            f"장르: {', '.join(m['genres'])}\n"
            f"평점: {m['rating']} (투표 {m['vote_count']}명)\n"
            f"줄거리: {doc.page_content}"
        )
    return "\n\n".join(blocks)


def recommend(question):
    """추천 답, 뽑은 조건, 필터, 찾은 영화를 돌려줍니다. 7단계 화면에서 이 함수를 씁니다."""
    condition = extract_condition(question)
    where = make_filter(condition)
    results = search(condition.query, where)

    if results:
        chain = PROMPT | get_model()
        answer = chain.invoke(
            {"count": len(results), "context": make_context(results), "question": question}
        ).content
    else:
        answer = "조건에 맞는 영화를 찾지 못했어요. 조건을 바꿔서 다시 물어봐 주세요."

    return {
        "question": question,
        "answer": answer,
        "condition": condition.model_dump(),
        "filter": where,
        "movies": [
            {**doc.metadata, "overview": doc.page_content, "similarity": round(similarity, 3)}
            for doc, similarity in results
        ],
    }


def matches(movie, condition):
    """찾은 영화가 뽑은 조건에 맞는지 필터와 따로 검사합니다."""
    return (
        (not condition["genres"] or any(g in movie["genres"] for g in condition["genres"]))
        and (not condition["months"] or movie["release_month"] in condition["months"])
        and (condition["min_rating"] is None or movie["rating"] >= condition["min_rating"])
    )


def main():
    questions = [
        "봄에 나온 로맨스 영화 추천해줘",
        "여름에 개봉한 평점 7점 이상 SF 영화 알려줘",
        "우주에 혼자 남겨진 사람 이야기 보고 싶어",
    ]
    saved = []
    for question in questions:
        result = recommend(question)
        saved.append(result)
        print(f"\n== {question}")
        print("검색어:", result["condition"]["query"])
        print("필터:", result["filter"])
        for m in result["movies"]:
            print(f"{m['similarity']:.3f} | {m['release_date']} | 평점 {m['rating']} "
                  f"| {m['title']} | {', '.join(m['genres'])}")
        print("\n" + result["answer"])
        titles = {m["title"] for m in result["movies"]}
        print("\n모두 조건에 맞음:", all(matches(m, result["condition"]) for m in result["movies"]))
        bold = set(re.findall(r"\*\*(.+?)\*\*", result["answer"]))
        print("굵게 쓴 제목 중 목록에 없는 것:", bold - titles)
        print("답에서 빠진 영화:", titles - bold)

    OUTPUT_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUTPUT_PATH} 저장 완료")


if __name__ == "__main__":
    main()

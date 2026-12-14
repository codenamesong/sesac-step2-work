"""절 이름 필터를 적용해 평가 질문별 Chroma 검색 결과를 저장합니다."""

import json
from pathlib import Path

from store_chunks import create_vector_store

TOP_K = 3
EVALUATION_QUESTIONS = [
    {
        "number": 1,
        "question": "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?",
        "section": "고용지원",
    },
    {
        "number": 2,
        "question": "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 훈련비를 최대 몇 퍼센트까지 지원받습니까?",
        "section": "고용지원",
    },
    {
        "number": 3,
        "question": "창업기숙사 서울센터의 정원은 몇 명입니까?",
        "section": "고용지원",
    },
    {
        "number": 4,
        "question": "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "section": "고용지원",
    },
    {
        "number": 5,
        "question": "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?",
        "section": "주거대출",
    },
]


def search_chunks(vector_store, question, section=None, k=TOP_K):
    """질문과 선택한 절 이름으로 가까운 청크를 검색합니다."""
    metadata_filter = {"section": section} if section else None
    matches = vector_store.similarity_search_with_score(
        question,
        k=k,
        filter=metadata_filter,
    )
    return [
        (document, 1.0 - distance)
        for document, distance in matches
    ]


def main():
    task_dir = Path(__file__).resolve().parent
    output_path = task_dir / "outputs" / "search_results.json"
    vector_store = create_vector_store()
    searches = []

    for item in EVALUATION_QUESTIONS:
        for section_filter in (None, item["section"]):
            matches = search_chunks(
                vector_store,
                item["question"],
                section=section_filter,
            )
            searches.append(
                {
                    "question_number": item["number"],
                    "question": item["question"],
                    "section_filter": section_filter,
                    "top_k": TOP_K,
                    "results": [
                        {
                            "rank": rank,
                            "similarity": round(similarity, 6),
                            "page": document.metadata.get("page"),
                            "section": document.metadata.get("section"),
                            "page_content": document.page_content,
                        }
                        for rank, (document, similarity) in enumerate(matches, start=1)
                    ],
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(searches, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"검색 횟수: {len(searches)}회")
    print(f"검색 결과 파일: {output_path}")
    print(f"문항 1 필터 없는 결과: {len(searches[0]['results'])}개")
    print(f"문항 1 절 필터 결과: {len(searches[1]['results'])}개")


if __name__ == "__main__":
    main()

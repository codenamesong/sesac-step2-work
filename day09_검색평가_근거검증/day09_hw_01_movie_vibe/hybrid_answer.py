"""고른 설정(하이브리드만)으로 검색해 근거 답변을 돌려주는 답 함수입니다. 대화 화면이 이 함수를 부릅니다."""

from answer import grounded_answer
from hybrid_search import hybrid_search
from movie_filter import describe, make_filter, to_where
from vector_store import get_vector_store

_store = get_vector_store()


def answer_question(question):
    """6단계 필터를 건 뒤(맞는 영화가 없으면 필터 없이) 하이브리드 검색 상위 3편으로 답합니다.

    돌려주는 값: {"answer": 답, "documents": 검색된 Document 3편, "filter": 뽑은 필터}
    """
    movie_filter = make_filter(question)
    where = to_where(movie_filter)
    if where and not _store.get(where=where)["ids"]:
        where = None
    documents = hybrid_search(question, 3, where)
    answer = grounded_answer(question, documents)["answer"]
    return {"answer": answer, "documents": documents, "filter": describe(movie_filter)}


if __name__ == "__main__":
    for question in [
        "랜스 오펜하임 감독 영화 뭐 있어?",
        "6월에 개봉한 SF 영화 알려줘",
        "이 영화들 중 넷플릭스에서 볼 수 있는 건 뭐야?",
    ]:
        result = answer_question(question)
        print(f"\n질문: {question}\n필터: {result['filter']}")
        print("검색된 영화:", ", ".join(doc.metadata["title"] for doc in result["documents"]))
        print("답:", result["answer"].strip())

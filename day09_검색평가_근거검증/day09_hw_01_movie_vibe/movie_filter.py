"""질문에서 메타데이터 필터를 만들어, 거른 영화 안에서 의미 검색합니다."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field

from documents import load_documents
from vector_store import get_vector_store, semantic_search

GOLDEN_PATH = Path(__file__).resolve().parent / "outputs" / "golden_set.json"

SYSTEM_PROMPT = """영화 질문에서 검색 조건만 뽑습니다.
- 질문에 글자 그대로 적힌 조건만 뽑습니다. 질문에 쓰이지 않은 감독, 배우, 장르, 원어, 개봉 월, 평점은
  영화를 알고 있더라도 추측해서 넣지 않고 비웁니다. 예: "OO의 감독은 누구야?"는 조건이 모두 비어 있습니다.
- 영화 제목과 줄거리 속 인물 이름은 조건이 아닙니다. 감독이나 배우로 물었을 때만 이름 조건입니다.
- 이름은 질문에 쓴 사람과 같은 사람을 아래 목록에서 찾아 목록의 표기 그대로 씁니다. 질문은 한글인데 목록은 영어이면
  발음이 같은 이름이 같은 사람입니다. 목록에 같은 사람이 없으면 비웁니다.
- 계절은 개봉 월로 바꿉니다. 봄은 3~5월, 여름은 6~8월, 가을은 9~11월, 겨울은 12월과 1~2월입니다.

감독 목록: {directors}
배우 목록: {cast}
장르 목록: {genres}
원어 코드: {languages}"""


class MovieFilter(BaseModel):
    directors: list[str] = Field(default_factory=list, description="질문에 든 감독. 감독 목록의 표기")
    cast: list[str] = Field(default_factory=list, description="질문에 든 배우. 배우 목록의 표기")
    genres: list[str] = Field(default_factory=list, description="질문에 든 장르. 장르 목록의 표기")
    months: list[int] = Field(default_factory=list, description="질문에 든 개봉 월(1~12)")
    original_language: Optional[str] = Field(None, description="질문에 든 원어 코드")
    min_rating: Optional[float] = Field(None, description="'평점 N점 이상' 같은 최소 평점")


@lru_cache(maxsize=1)
def _chain():
    metadatas = [doc.metadata for doc in load_documents()]
    names = lambda key: ", ".join(sorted({name for m in metadatas for name in m[key]}))
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")]).partial(
        directors=names("directors"),
        cast=names("cast"),
        genres=", ".join(sorted({g for m in metadatas for g in m["genres"]})),
        languages=", ".join(sorted({m["original_language"] for m in metadatas})),
    )
    return prompt | ChatUpstage(model="solar-mini-4-5", temperature=0).with_structured_output(MovieFilter)


@lru_cache(maxsize=1)
def _store():
    return get_vector_store()


def make_filter(question):
    return _chain().invoke({"question": question})


def to_where(movie_filter):
    """조건끼리는 모두 맞아야 하고, 같은 조건 안의 여러 값(이름, 장르, 월)은 하나만 맞아도 됩니다. 조건이 없으면 None."""
    either = lambda clauses: clauses[0] if len(clauses) == 1 else {"$or": clauses}
    clauses = []
    if movie_filter.directors:
        clauses.append(either([{"directors": {"$contains": name}} for name in movie_filter.directors]))
    if movie_filter.cast:
        clauses.append(either([{"cast": {"$contains": name}} for name in movie_filter.cast]))
    if movie_filter.genres:
        clauses.append(either([{"genres": {"$contains": genre}} for genre in movie_filter.genres]))
    if movie_filter.months:
        clauses.append({"release_month": {"$in": movie_filter.months}})
    if movie_filter.original_language:
        clauses.append({"original_language": {"$eq": movie_filter.original_language}})
    if movie_filter.min_rating is not None:
        clauses.append({"vote_average": {"$gte": movie_filter.min_rating}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def filtered_search(question, k=3):
    """(뽑은 필터, [(Document, 유사도)]) 를 돌려줍니다. 조건이 없거나 맞는 영화가 없으면 거르지 않고 찾습니다."""
    movie_filter = make_filter(question)
    where = to_where(movie_filter)
    results = semantic_search(_store(), question, k, where) if where else []
    if not results:
        results = semantic_search(_store(), question, k)
    return movie_filter, results


def describe(movie_filter):
    return movie_filter.model_dump(exclude_none=True, exclude_defaults=True)


if __name__ == "__main__":
    for question in [
        "랜스 오펜하임 감독 영화 뭐 있어?",
        "여름에 개봉한 SF 영화 알려줘",
        "평점 8점 이상인 한국 영화 알려줘",
    ]:
        movie_filter, results = filtered_search(question)
        print(f"\n질문: {question}\n필터: {describe(movie_filter)}")
        for doc, score in results:
            m = doc.metadata
            print(
                f"  {m['title']} (유사도 {score:.3f}) 감독 {m['directors']} 장르 {m['genres']} "
                f"{m['release_month']}월 원어 {m['original_language']} 평점 {m['vote_average']}"
            )

    # 골든셋 문서 안 문항에서 필터 때문에 근거 영화가 빠지는지 봅니다
    store = _store()
    rows = [row for row in json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if row["type"] != "문서 밖"]
    lost, with_filter = [], 0
    for row in rows:
        where = to_where(make_filter(row["input"]))
        ids = {int(i) for i in store.get(where=where)["ids"]} if where else set()
        with_filter += bool(ids)  # 맞는 영화가 없으면 거르지 않으므로 필터를 건 것으로 세지 않습니다
        missing = [t for i, t in zip(row["evidence_ids"], row["evidence_titles"]) if ids and i not in ids]
        if missing:
            lost.append((row["no"], row["input"], missing))
    print(f"\n골든셋 {len(rows)}문항 중 필터가 걸린 문항 {with_filter}개, 근거 영화가 빠진 문항 {len(lost)}개")
    for no, question, missing in lost:
        print(f"  {no}번 {question} -> 빠진 영화 {missing}")

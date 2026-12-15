"""Kiwi 명사 키워드 검색(BM25)과 의미 검색의 순위를 합치는 하이브리드 검색입니다."""

import json
from functools import lru_cache
from pathlib import Path

from kiwipiepy import Kiwi
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from documents import load_documents
from vector_store import get_vector_store, semantic_search

GOLDEN_PATH = Path(__file__).resolve().parent / "outputs" / "golden_set.json"
NOUN_TAGS = ("NNG", "NNP", "SL", "SN")  # 일반명사, 고유명사, 영문, 숫자


@lru_cache(maxsize=1)
def _kiwi():
    return Kiwi()


@lru_cache(maxsize=1)
def _store():
    return get_vector_store()


@lru_cache(maxsize=1)
def _documents():
    return load_documents()


def kiwi_tokens(text):
    return [token.form for token in _kiwi().tokenize(text) if token.tag in NOUN_TAGS]


def _pool(where):
    """where 에 맞는 영화만 돌려줍니다. 조건이 없거나 맞는 영화가 없으면 전체입니다."""
    if where:
        ids = set(_store().get(where=where)["ids"])
        pool = [doc for doc in _documents() if doc.id in ids]
        if pool:
            return pool
    return _documents()


def _keyword_retriever(k, where):
    return BM25Retriever.from_documents(_pool(where), preprocess_func=kiwi_tokens, k=k)


def keyword_search(question, k=3, where=None):
    return _keyword_retriever(k, where).invoke(question)


def hybrid_search(question, k=3, where=None):
    """키워드 검색 후보 10편과 의미 검색 후보 10편의 순위를 RRF 로 합쳐 상위 k편을 돌려줍니다."""
    pool = _pool(where)
    # 맞는 영화가 없어 전체로 찾을 때는 의미 검색에도 필터를 걸지 않습니다
    search_kwargs = {"k": 10, "filter": where} if where and len(pool) < len(_documents()) else {"k": 10}
    ensemble = EnsembleRetriever(
        retrievers=[
            BM25Retriever.from_documents(pool, preprocess_func=kiwi_tokens, k=10),
            _store().as_retriever(search_kwargs=search_kwargs),
        ],
        weights=[0.5, 0.5],
    )
    return ensemble.invoke(question)[:k]


if __name__ == "__main__":
    golden = {row["no"]: row for row in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))}
    for no in (11, 40, 42):
        row = golden[no]
        evidence = set(row["evidence_ids"])
        results = {
            "의미 검색": [doc for doc, _ in semantic_search(_store(), row["input"], k=10)],
            "키워드 검색": keyword_search(row["input"], k=10),
            "하이브리드 검색": hybrid_search(row["input"], k=10),
        }
        print(f"\n[{no}번 {row['type']}] {row['input']}\n  근거 영화: {row['evidence_titles']}")
        for name, docs in results.items():
            ids = [doc.metadata["id"] for doc in docs]
            ranks = [f"{ids.index(i) + 1}위" if i in ids else "10위 밖" for i in row["evidence_ids"]]
            top3 = ", ".join(f"{'★' if doc.metadata['id'] in evidence else ''}{doc.metadata['title']}" for doc in docs[:3])
            print(f"  {name}: {top3} | 근거 영화 순위 {ranks}")

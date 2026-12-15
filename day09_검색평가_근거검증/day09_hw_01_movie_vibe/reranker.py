"""질문과 후보 영화를 한 편씩 짝지어 점수를 매기고, 점수 높은 순으로 다시 정렬하는 리랭킹입니다."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from vector_store import get_vector_store, semantic_search

MODEL_NAME = "dragonkue/bge-reranker-v2-m3-ko"
GOLDEN_PATH = Path(__file__).resolve().parent / "outputs" / "golden_set.json"


@lru_cache(maxsize=1)
def _model():
    """모델은 처음 부를 때 한 번만 불러옵니다. 점수는 시그모이드로 0~1 사이로 맞춥니다."""
    return CrossEncoder(MODEL_NAME, max_length=512, activation_fn=torch.nn.Sigmoid())


def rerank(question, documents, k=3):
    """후보 Document 를 질문과의 관련도 점수로 다시 정렬해 상위 k편을 [(Document, 점수)] 로 돌려줍니다."""
    if not documents:
        return []
    ranked = _model().rank(question, [doc.page_content for doc in documents], top_k=k)
    return [(documents[item["corpus_id"]], float(item["score"])) for item in ranked]


if __name__ == "__main__":
    store = get_vector_store()
    golden = {row["no"]: row for row in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))}
    for no in (31, 40, 42):
        row = golden[no]
        evidence = set(row["evidence_ids"])
        mark = lambda doc: "★" if doc.metadata["id"] in evidence else ""
        candidates = [doc for doc, _ in semantic_search(store, row["input"], k=10)]
        print(f"\n[{no}번 {row['type']}] {row['input']}\n  근거 영화: {row['evidence_titles']}")
        print("  리랭킹 전 후보 10편 순서:", ", ".join(f"{mark(doc)}{doc.metadata['title']}" for doc in candidates))
        print("  리랭킹 뒤 상위 3편:")
        for doc, score in rerank(row["input"], candidates, k=3):
            print(f"    {mark(doc)}{doc.metadata['title']} (점수 {score:.3f})")

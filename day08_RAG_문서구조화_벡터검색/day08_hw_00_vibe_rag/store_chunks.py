"""2단계 청크를 Solar 벡터로 바꿔 Chroma에 저장합니다."""

import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embed_model import create_embeddings

COLLECTION_NAME = "youth_welfare_chunks"


def load_chunks():
    """저장된 청크를 LangChain Document로 읽습니다."""
    task_dir = Path(__file__).resolve().parent
    chunks_path = task_dir / "outputs" / "chunks.json"
    items = json.loads(chunks_path.read_text(encoding="utf-8"))
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in items
    ]


def make_chunk_id(document):
    """내용과 metadata가 같은 청크에 항상 같은 ID를 만듭니다."""
    stable_content = json.dumps(
        {"page_content": document.page_content, "metadata": document.metadata},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(stable_content.encode("utf-8")).hexdigest()


def create_vector_store():
    """코사인 거리 컬렉션을 과제 폴더의 chroma_db에 연결합니다."""
    task_dir = Path(__file__).resolve().parent
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(task_dir / "chroma_db"),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def main():
    chunks = load_chunks()
    ids = [make_chunk_id(chunk) for chunk in chunks]
    vector_store = create_vector_store()
    vector_store.add_documents(documents=chunks, ids=ids)

    stored_count = len(vector_store.get()["ids"])
    print(f"입력 청크 수: {len(chunks)}개")
    print(f"저장된 청크 수: {stored_count}개")
    print(f"저장 위치: {Path(__file__).resolve().parent / 'chroma_db'}")


if __name__ == "__main__":
    main()

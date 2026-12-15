"""영화 Document 를 Chroma 에 적재하고 의미 검색합니다."""

from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

from documents import load_documents

TASK_DIR = Path(__file__).resolve().parent
CHROMA_DIR = TASK_DIR / "chroma_db"

for parent in TASK_DIR.parents:
    load_dotenv(parent / ".env")


def get_vector_store():
    return Chroma(
        collection_name="movies_2026",
        embedding_function=UpstageEmbeddings(model="solar-embedding-2"),
        persist_directory=str(CHROMA_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def index_documents(store):
    documents = load_documents()
    # 같은 id 는 덮어쓰므로 여러 번 실행해도 영화가 늘지 않습니다
    store.add_documents(documents, ids=[doc.id for doc in documents])


def semantic_search(store, query, k=3, where=None):
    """(Document, 유사도) 목록을 돌려줍니다. 유사도는 1에 가까울수록 비슷합니다. where 가 있으면 그 조건에 맞는 영화 안에서 찾습니다."""
    return store.similarity_search_with_relevance_scores(query, k=k, filter=where)


if __name__ == "__main__":
    store = get_vector_store()
    print(f"Document 수: {len(load_documents())}")
    for attempt in (1, 2):
        index_documents(store)
        print(f"적재 {attempt}번째 뒤 벡터 DB 의 영화 수: {len(store.get()['ids'])}")

    query = "전쟁이 끝난 뒤 왕이 아내와 아들에게 돌아가려고 괴물과 폭풍을 헤쳐 나가는 영화"
    print(f"\n질문: {query}")
    for rank, (doc, score) in enumerate(semantic_search(store, query), start=1):
        print(f"{rank}위 {doc.metadata['title']} (유사도 {score:.3f})")

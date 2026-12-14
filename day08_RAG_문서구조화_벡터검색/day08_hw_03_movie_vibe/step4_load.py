"""4단계: 영화 Document 를 임베딩해 Chroma(chroma_db/)에 적재합니다.

이 폴더에서 실행합니다: uv run python step4_load.py
"""

from functools import cache

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

from step3_documents import load_documents


@cache  # 처음 한 번만 열고, 다음부터는 같은 것을 돌려줍니다
def get_vector_store():
    """영화를 저장하는 Chroma 를 엽니다. 뒤 단계도 이 함수를 씁니다."""
    load_dotenv()
    return Chroma(
        collection_name="movies_2026",
        embedding_function=UpstageEmbeddings(model="solar-embedding-2"),
        persist_directory="chroma_db",
        collection_configuration={"hnsw": {"space": "cosine"}},  # 처음 만들 때만 적용
    )


def main():
    documents = load_documents()
    # 영화 id 를 저장 id 로 쓰면 다시 실행해도 덮어써서 중복이 생기지 않습니다.
    ids = [str(doc.metadata["id"]) for doc in documents]

    store = get_vector_store()
    store.add_documents(documents, ids=ids)

    first = store.get(ids=ids[:1])
    print(f"Document {len(documents)}개, 저장된 영화 {len(store.get()['ids'])}편")
    print("거리 기준:", store._collection.configuration_json["hnsw"]["space"])
    print("첫 영화 metadata:", first["metadatas"][0])


if __name__ == "__main__":
    main()

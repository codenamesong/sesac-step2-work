"""3단계: 모은 영화를 영화마다 Document 하나로 만들어 outputs/documents.json 에 저장합니다.

이 폴더에서 실행합니다: uv run python step3_documents.py
"""

import json
from pathlib import Path

from langchain_core.documents import Document

PATH = Path("outputs/documents.json")


def make_document(movie, genre_names):
    """영화 1편을 Document 1개로 바꿉니다."""
    return Document(
        page_content=movie["overview"].strip(),  # 임베딩할 글은 줄거리만
        metadata={
            "id": movie["id"],
            "title": movie["title"],
            "genres": [genre_names[genre_id] for genre_id in movie["genre_ids"]],
            "release_date": movie["release_date"],
            "release_month": int(movie["release_date"][5:7]),  # "2026-10-21" → 10
            "rating": movie["vote_average"],
            "vote_count": movie["vote_count"],
            "original_language": movie["original_language"],
        },
    )


def load_documents():
    """저장한 파일을 다시 Document 목록으로 읽습니다."""
    return [Document(**item) for item in json.loads(PATH.read_text(encoding="utf-8"))]


def main():
    movies = json.loads(Path("outputs/movies.json").read_text(encoding="utf-8"))
    genres = json.loads(Path("outputs/genres.json").read_text(encoding="utf-8"))
    genre_names = {genre["id"]: genre["name"] for genre in genres}

    documents = [make_document(movie, genre_names) for movie in movies]
    PATH.write_text(
        json.dumps([doc.model_dump() for doc in documents], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("첫 Document:")
    print("page_content:", documents[0].page_content)
    print("metadata:", documents[0].metadata)
    print(f"Document {len(documents)}개, 모은 영화 {len(movies)}편")
    for key in documents[0].metadata:
        types = {type(doc.metadata[key]).__name__ for doc in documents}
        print(f"  {key}: {', '.join(sorted(types))}")
    print("장르 목록 안의 값 종류:",
          {type(name).__name__ for doc in documents for name in doc.metadata["genres"]})
    print("장르가 빈 영화:", sum(not doc.metadata["genres"] for doc in documents), "편")
    print("다시 읽어도 같은지:", load_documents() == documents)


if __name__ == "__main__":
    main()

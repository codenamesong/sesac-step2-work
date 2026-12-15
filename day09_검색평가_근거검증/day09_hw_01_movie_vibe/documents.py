"""영화 데이터를 영화 하나당 Document 하나로 만듭니다."""

import json
import re
from pathlib import Path

from langchain_core.documents import Document

DATA_PATH = Path(__file__).parent / "data" / "movies_2026.jsonl"

METADATA_KEYS = [
    "id",
    "title",
    "original_title",
    "release_date",
    "genres",
    "runtime",
    "vote_average",
    "vote_count",
    "original_language",
    "directors",
    "directors_original",
    "cast",
    "cast_original",
    "poster_path",
]


def make_page_content(movie):
    return "\n".join(
        [
            f"제목: {movie['title']}",
            f"원제: {movie['original_title']}",
            f"장르: {', '.join(movie['genres'])}",
            f"감독: {', '.join(movie['directors'])}",
            f"출연: {', '.join(movie['cast'])}",
            f"개봉일: {movie['release_date']}",
            f"평점: {movie['vote_average']}",
            f"상영 시간: {movie['runtime']}분",
            f"원어: {movie['original_language']}",
            f"줄거리: {movie['overview']}",
        ]
    )


def load_documents():
    documents = []
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines():
        movie = json.loads(line)
        metadata = {key: movie[key] for key in METADATA_KEYS}
        metadata["release_month"] = int(movie["release_date"][5:7])
        documents.append(
            Document(
                id=str(movie["id"]),
                page_content=make_page_content(movie),
                metadata=metadata,
            )
        )
    return documents


if __name__ == "__main__":
    documents = load_documents()
    movie_count = len(DATA_PATH.read_text(encoding="utf-8").splitlines())
    print(f"영화 수: {movie_count}, Document 수: {len(documents)}")

    # 한글이 한 글자도 없는 감독이나 배우가 있는 첫 영화
    hangul = re.compile("[가-힣]")
    example = next(
        doc
        for doc in documents
        if any(
            not hangul.search(name)
            for name in doc.metadata["directors"] + doc.metadata["cast"]
        )
    )
    print("\n[page_content]")
    print(example.page_content)
    print("\n[metadata]")
    print(json.dumps(example.metadata, ensure_ascii=False, indent=2))

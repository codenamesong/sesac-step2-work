"""5단계: 줄거리의 뜻으로 영화를 찾고 metadata 조건으로 거릅니다.

이 폴더에서 실행합니다: uv run python step5_search.py
"""

import json
from pathlib import Path

from step4_load import get_vector_store

OUTPUT_PATH = Path("outputs/step5_search_results.json")


def search(query, filter=None, k=5):
    """(영화 Document, 유사도) 목록을 돌려줍니다. 6단계에서도 이 함수를 씁니다."""
    results = get_vector_store().similarity_search_with_score(query, k=k, filter=filter)
    # 코사인 거리라서 유사도는 1 - 거리입니다.
    return [(doc, 1 - distance) for doc, distance in results]


def main():
    family = {"genres": {"$contains": "가족"}}
    animation = {"genres": {"$contains": "애니메이션"}}
    good = {"rating": {"$gte": 7}}
    spring = {"release_month": {"$in": [3, 4, 5]}}

    # (이름, 질문, 필터, 영화가 조건에 맞는지 검사하는 함수)
    searches = [
        ("미션 A 뜻으로만", "가족이 함께 볼 영화", None, None),
        ("미션 B 조건 하나", "가족이 함께 볼 영화", family,
         lambda m: "가족" in m["genres"]),
        ("미션 C $and와 $or", "가족이 함께 볼 영화",
         {"$and": [{"$or": [family, animation]}, good]},
         lambda m: ("가족" in m["genres"] or "애니메이션" in m["genres"]) and m["rating"] >= 7),
        ("확인 1 필터 없음", "봄에 개봉한 평점 7점 이상 영화", None, None),
        ("확인 2 필터 있음", "봄에 개봉한 평점 7점 이상 영화",
         {"$and": [spring, good]},
         lambda m: m["release_month"] in (3, 4, 5) and m["rating"] >= 7),
    ]

    saved = []
    for name, query, filter, matches in searches:
        results = search(query, filter)
        print(f"\n== {name}: {query}")
        movies = []
        for doc, similarity in results:
            m = doc.metadata
            movie = {
                "title": m["title"],
                "release_date": m["release_date"],
                "genres": m["genres"],
                "rating": m["rating"],
                "vote_count": m["vote_count"],
                "similarity": round(similarity, 3),
            }
            movies.append(movie)
            print(f"{similarity:.3f} | {m['release_date']} | 평점 {m['rating']} (투표 {m['vote_count']}) "
                  f"| {m['title']} | {', '.join(m['genres'])}")

        all_match = None
        if matches:
            all_match = all(matches(doc.metadata) for doc, _ in results)
            print("모두 조건에 맞음:", all_match)
        saved.append({"name": name, "query": query, "filter": filter,
                      "all_match": all_match, "results": movies})

    OUTPUT_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{OUTPUT_PATH} 저장 완료")


if __name__ == "__main__":
    main()

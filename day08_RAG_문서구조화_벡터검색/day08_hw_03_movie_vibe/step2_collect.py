"""2단계: 2026년 한국 극장 개봉 영화를 모아 outputs/movies.json 에 저장합니다.

이 폴더에서 실행합니다: uv run python step2_collect.py
"""

import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

PARAMS = {
    "language": "ko-KR",           # 제목과 줄거리를 한국어로 받습니다
    "region": "KR",                # 한국 개봉일을 기준으로 합니다
    "with_release_type": "2|3",    # 극장 개봉작만 (2: 제한 개봉, 3: 일반 개봉)
    "release_date.gte": "2026-01-01",
    "release_date.lte": "2026-12-14",          # 아직 개봉하지 않은 영화는 뺍니다
    "primary_release_date.gte": "2026-01-01",  # 옛 영화의 재개봉을 뺍니다
    "primary_release_date.lte": "2026-12-14",
}
PAGES = 10


def collect_movies():
    """영화 목록을 1쪽부터 PAGES 쪽까지 불러 모읍니다."""
    load_dotenv()  # 위쪽 폴더의 .env 를 찾아 읽습니다
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print("토큰 있음:", bool(token))  # 토큰 값은 출력하지 않습니다

    movies = []
    for page in range(1, PAGES + 1):
        response = requests.get(
            "https://api.themoviedb.org/3/discover/movie",
            params={**PARAMS, "page": page},
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )
        print(f"{page}쪽 상태 코드:", response.status_code)
        response.raise_for_status()  # 실패하면 여기서 멈춥니다
        movies += response.json()["results"]
    return movies


def main():
    movies = collect_movies()
    unique = list({movie["id"]: movie for movie in movies}.values())  # 같은 영화는 하나만
    saved = [movie for movie in unique if movie["overview"].strip()]  # 빈 줄거리는 뺍니다

    Path("outputs/movies.json").write_text(
        json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"받은 영화 {len(movies)}편, 중복 {len(movies) - len(unique)}편, "
          f"줄거리 없음 {len(unique) - len(saved)}편 → 저장 {len(saved)}편")
    print("개봉일이 2026년이 아닌 영화:",
          sum(not movie["release_date"].startswith("2026") for movie in saved), "편")
    print("줄거리가 빈 영화:", sum(not movie["overview"].strip() for movie in saved), "편")
    print("제목에 한글이 없는 영화:",
          [movie["title"] for movie in saved if not re.search("[가-힣]", movie["title"])])
    first = saved[0]
    print(f"첫 영화: {first['title']} ({first['release_date']})")
    print(first["overview"])


if __name__ == "__main__":
    main()

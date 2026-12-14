"""1단계: TMDB 장르 목록을 한 번 불러 outputs/genres.json 에 저장합니다.

이 폴더에서 실행합니다: uv run python step1_genres.py
"""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()  # 위쪽 폴더의 .env 를 찾아 읽습니다
token = os.getenv("TMDB_ACCESS_TOKEN")
print("토큰 있음:", bool(token))  # 토큰 값은 출력하지 않습니다

response = requests.get(
    "https://api.themoviedb.org/3/genre/movie/list",
    params={"language": "ko-KR"},                  # 장르 이름을 한국어로 받습니다
    headers={"Authorization": f"Bearer {token}"},  # 토큰은 주소가 아니라 헤더에 담습니다
    timeout=10,
)
print("상태 코드:", response.status_code)
response.raise_for_status()  # 실패하면 여기서 멈춥니다

genres = response.json()["genres"]
Path("outputs/genres.json").write_text(
    json.dumps(genres, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"장르 {len(genres)}개:", ", ".join(genre["name"] for genre in genres))

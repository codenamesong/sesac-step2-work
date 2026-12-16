"""YouTube 검색과 영상 상세 조회 LangChain 도구입니다."""

import re
from pathlib import Path
from urllib.parse import unquote

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


API_BASE = "https://youtube.googleapis.com/youtube/v3"


def _youtube_api_key():
    """이 파일의 상위 폴더에 있는 .env에서 YouTube API 키를 찾습니다."""
    for folder in Path(__file__).resolve().parents:
        env_path = folder / ".env"
        if env_path.is_file():
            key = dotenv_values(env_path).get("YOUTUBE_API_KEY")
            if key:
                return unquote(key.strip())
    return None


def _request_youtube(endpoint: str, params: dict) -> tuple[dict | None, str | None]:
    """YouTube API를 요청해 JSON 데이터 또는 안내 문장을 돌려줍니다."""
    key = _youtube_api_key()
    if not key:
        return None, "YOUTUBE_API_KEY를 상위 .env 파일에서 찾을 수 없습니다. API 키 설정을 확인해 주세요."

    try:
        response = requests.get(
            f"{API_BASE}/{endpoint}",
            params={**params, "key": key},
            timeout=10,
        )
    except requests.RequestException:
        return None, "YouTube API에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."

    try:
        data = response.json()
    except ValueError:
        return None, "YouTube API 응답을 읽을 수 없습니다. 잠시 후 다시 시도해 주세요."

    if not response.ok:
        error = data.get("error", {})
        reasons = {
            item.get("reason")
            for item in error.get("errors", [])
            if isinstance(item, dict)
        }
        if reasons.intersection({"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}):
            return None, "YouTube API 할당량을 모두 사용했습니다. 할당량이 초기화된 뒤 다시 시도해 주세요."
        if reasons.intersection({"keyInvalid", "accessNotConfigured", "API_KEY_INVALID"}):
            return None, "YouTube API 키가 올바르지 않거나 API 사용 설정이 필요합니다. 키와 Google Cloud 설정을 확인해 주세요."
        return None, f"YouTube API 요청에 실패했습니다(HTTP {response.status_code}). 요청 정보와 API 설정을 확인해 주세요."

    return data, None


class SearchVideosInput(BaseModel):
    """YouTube 영상 검색 입력값입니다."""

    query: str = Field(description="검색할 영상 주제나 키워드")


class VideoDetailsInput(BaseModel):
    """YouTube 영상 상세 조회 입력값입니다."""

    video_id: str = Field(description="검색 결과나 YouTube 주소에서 확인한 영상 ID")


@tool(args_schema=SearchVideosInput)
def search_youtube_videos(query: str) -> str:
    """검색어와 관련된 YouTube 영상을 최대 5개 찾고 제목, 채널, 영상 ID, 주소를 돌려줍니다."""
    search_query = query.strip()
    if not search_query:
        return "검색어가 비어 있습니다. 찾을 영상의 주제나 키워드를 입력해 주세요."

    data, error = _request_youtube(
        "search",
        {
            "part": "snippet",
            "q": search_query,
            "type": "video",
            "maxResults": 5,
            "regionCode": "KR",
            "relevanceLanguage": "ko",
        },
    )
    if error:
        return error

    results = []
    for item in data.get("items", []):
        video_id = item.get("id", {}).get("videoId")
        snippet = item.get("snippet", {})
        if not video_id:
            continue
        results.append(
            "\n".join(
                [
                    f"제목: {snippet.get('title', '정보 없음')}",
                    f"채널: {snippet.get('channelTitle', '정보 없음')}",
                    f"영상 ID: {video_id}",
                    f"주소: https://www.youtube.com/watch?v={video_id}",
                ]
            )
        )

    if not results:
        return f"'{search_query}' 검색 결과 영상이 없습니다. 다른 검색어로 다시 시도해 주세요."
    return "\n\n".join(results)


def _format_count(value) -> str:
    """API 숫자 문자열을 천 단위 구분 기호와 함께 표시합니다."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "정보 없음"


def _format_duration(value: str | None) -> str:
    """YouTube ISO 8601 길이를 사람이 읽기 쉬운 한국어로 바꿉니다."""
    if not value:
        return "정보 없음"
    if value == "P0D":
        return "실시간 영상으로 길이 정보가 없습니다."

    match = re.fullmatch(
        r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?",
        value,
    )
    if not match:
        return f"정보 없음 (API 값: {value})"

    days, hours, minutes, seconds = match.groups()
    total_seconds = (
        int(days or 0) * 86400
        + int(hours or 0) * 3600
        + int(minutes or 0) * 60
        + int(float(seconds or 0))
    )
    if total_seconds == 0:
        return "0초"

    parts = []
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        parts.append(f"{hours}시간")
    if minutes:
        parts.append(f"{minutes}분")
    if seconds:
        parts.append(f"{seconds}초")
    return " ".join(parts)


@tool(args_schema=VideoDetailsInput)
def get_video_details(video_id: str) -> str:
    """영상 ID로 YouTube 영상의 제목, 채널, 조회수, 좋아요 수, 길이를 조회합니다."""
    video_id = video_id.strip()
    if not video_id:
        return "영상 ID가 비어 있습니다. 먼저 영상을 검색하거나 영상 ID를 입력해 주세요."

    data, error = _request_youtube(
        "videos",
        {
            "part": "snippet,statistics,contentDetails",
            "id": video_id,
        },
    )
    if error:
        return error

    items = data.get("items", [])
    if not items:
        return "해당 영상 ID의 공개 정보를 찾을 수 없습니다. ID가 맞는지 확인해 주세요."

    video = items[0]
    snippet = video.get("snippet", {})
    statistics = video.get("statistics", {})
    content_details = video.get("contentDetails", {})
    return "\n".join(
        [
            f"제목: {snippet.get('title', '정보 없음')}",
            f"채널: {snippet.get('channelTitle', '정보 없음')}",
            f"조회수: {_format_count(statistics.get('viewCount'))}",
            f"좋아요: {_format_count(statistics.get('likeCount'))}",
            f"길이: {_format_duration(content_details.get('duration'))}",
            f"주소: https://www.youtube.com/watch?v={video_id}",
        ]
    )


if __name__ == "__main__":
    search_result = search_youtube_videos.invoke({"query": "면접 준비"})
    print("--- 검색 결과 ---")
    print(search_result)

    match = re.search(r"^영상 ID: ([A-Za-z0-9_-]+)$", search_result, re.MULTILINE)
    if match:
        details = get_video_details.invoke({"video_id": match.group(1)})
        print("--- 첫 영상 상세 정보 ---")
        print(details)

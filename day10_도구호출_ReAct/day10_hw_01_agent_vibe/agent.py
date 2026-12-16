"""1~3단계 도구를 Solar와 묶은 일정·공부 도우미 에이전트입니다."""

import os
from datetime import date
from pathlib import Path

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from calendar_tools import days_until, find_anniversaries, find_holidays
from todo_tools import add_todo, list_todos
from youtube_tools import get_video_details, search_youtube_videos


HERE = Path(__file__).resolve().parent
ENV_FOLDERS = (HERE.parents[2], HERE.parents[1], HERE.parent, HERE)
TOOLS = [
    find_holidays,
    find_anniversaries,
    days_until,
    add_todo,
    list_todos,
    search_youtube_videos,
    get_video_details,
]


def _load_env():
    """상위 폴더부터 과제 폴더까지의 .env 값을 읽습니다."""
    for folder in ENV_FOLDERS:
        env_path = folder / ".env"
        if env_path.is_file():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value


def _system_prompt(today: date) -> str:
    """오늘 날짜를 포함한 시스템 프롬프트를 만듭니다."""
    return f"""[역할]
너는 한국 취업준비생의 일정과 공부를 돕는 도우미다.

[규칙]
- 오늘 날짜는 {today.isoformat()}이다. '오늘', '이번 달', '내년'은 이 날짜를 기준으로 해석한다.
- 공휴일 질문은 find_holidays, 기념일 질문은 find_anniversaries를 사용한다.
- 남은 날은 days_until로 계산한다. 공휴일까지 남은 날을 물으면 가장 가까운 미래 공휴일 날짜를 사용한다.
- 할 일 등록은 add_todo, 조회는 list_todos를 사용한다. 특정 날짜의 조회에는 날짜를 넘기고, 전체 조회에는 날짜를 생략한다.
- 영상 검색은 search_youtube_videos를 사용한다. 조회수·좋아요·길이는 검색 결과의 영상 ID로 get_video_details를 호출한다.
- 검색 결과에서 상세 정보를 요청하면, 사용자가 개수나 대상을 지정하지 않은 경우 첫 번째 영상 하나만 get_video_details로 조회한다. 여러 영상의 상세정보는 사용자가 분명히 요청한 경우에만 조회한다.
- 질문에 필요한 도구만 사용한다. 도구 결과에 없는 날짜, 숫자, 영상 정보를 만들지 않는다.
- 도구가 오류나 결과 없음을 반환하면 그 내용을 그대로 알린다.

[출력 형식]
- 한국어로 간결하게 답한다.
- 날짜는 YYYY-MM-DD 형식으로 표시한다.
- 영상은 제목, 채널, 주소를 표시하고, 요청받은 경우에만 조회수·좋아요·길이를 덧붙인다.
- 도구 결과가 없거나 오류가 있으면 그 상태를 분명히 알린다."""


def make_agent(today: date | None = None):
    """Solar와 1~3단계 도구를 연결한 에이전트를 만듭니다."""
    _load_env()
    if not os.environ.get("UPSTAGE_API_KEY"):
        raise RuntimeError("UPSTAGE_API_KEY를 상위 .env 파일에 설정해 주세요.")

    model = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )
    return create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=_system_prompt(today or date.today()),
    )


def invoke_agent(messages: list[dict]):
    """대화 메시지를 에이전트에 전달하고 전체 결과를 돌려줍니다."""
    return make_agent().invoke({"messages": messages})


def _show_messages(messages):
    """에이전트의 질문, 도구 요청, 도구 결과, 답을 순서대로 출력합니다."""
    for message in messages:
        if message.type == "human":
            print(f"[질문]\n{message.content}")
        elif message.type == "ai" and message.tool_calls:
            for call in message.tool_calls:
                print(f"[도구 요청] {call['name']}({call['args']})")
        elif message.type == "tool":
            print(f"[도구 결과] {message.name}\n{message.content}")
        elif message.type == "ai" and message.content:
            print(f"[최종 답]\n{message.content}")


if __name__ == "__main__":
    question = "이번 달 공휴일이 언제고, 그날까지 며칠 남았어?"
    try:
        result = invoke_agent([{"role": "user", "content": question}])
    except Exception as error:
        print(f"에이전트를 실행하지 못했습니다: {error}")
    else:
        _show_messages(result["messages"])

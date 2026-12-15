"""Streamlit 대화 화면: 9단계 답 함수로 근거 번호가 붙은 답과 근거 영화 카드를 보입니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
import re
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다
for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):  # 저장소 맨 위, 내작업, 9일차 폴더, 과제 폴더의 .env 를 차례로 읽습니다
    if (folder / ".env").exists():
        for key, value in dotenv_values(folder / ".env").items():
            if value:  # 빈 값은 건너뛰어, 같은 키는 가까운 폴더의 값이 남습니다
                os.environ[key] = value

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."  # TMDB 이용약관이 요구하는 출처 고지
POSTER_URL = "https://image.tmdb.org/t/p/w500"  # data/README.md 가 알려 준 포스터 주소. 뒤에 poster_path 를 붙입니다
GUIDE = "영화 제목, 감독, 배우, 장르, 개봉 월, 원어, 평점으로 물어보세요. 예: 6월에 개봉한 SF 영화 알려줘"


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 벡터 DB 와 모델을 다시 만들지 않습니다
def load_answer():
    """9단계 답 함수를 불러오고, 첫 질문이 느리지 않게 질문 하나로 미리 돌려 둡니다."""
    from hybrid_answer import answer_question

    answer_question("크리스토퍼 놀란 감독 영화 알려줘")
    return answer_question


def make_reply(messages):
    """마지막 질문을 받아 답 글과, 답에서 인용한 번호의 영화 카드 정보를 돌려줍니다."""
    from answer import NO_ANSWER

    result = load_answer()(messages[-1]["content"])
    answer = result["answer"].strip()
    cited = []
    for number in re.findall(r"\[(\d+)\]", answer):  # 답에 쓰인 근거 번호를 처음 나온 순서대로 모읍니다
        if int(number) not in cited and int(number) <= len(result["documents"]):
            cited.append(int(number))
    movies = []
    for number in cited:
        meta = result["documents"][number - 1].metadata
        movies.append(
            {
                "number": number,
                "title": meta["title"],
                "poster": POSTER_URL + meta["poster_path"] if meta.get("poster_path") else None,
                "release_date": meta["release_date"],
                "rating": meta["vote_average"],
                "genres": ", ".join(meta["genres"]),
                "directors": ", ".join(meta["directors"]),
            }
        )
    return {"content": answer, "movies": movies, "refused": answer == NO_ANSWER}


def show_reply(reply):
    """답 글을 보이고, 확인 불가면 안내 상자를, 아니면 근거 영화 카드를 가로로 보입니다."""
    st.markdown(reply["content"])
    if reply["refused"]:
        st.info(GUIDE)
    elif reply["movies"]:
        for column, movie in zip(st.columns(3), reply["movies"]):  # 카드가 한 장이어도 가로 3칸 크기를 지킵니다(검색은 3편까지)
            with column:
                if movie["poster"]:
                    st.image(movie["poster"], width="stretch")
                st.markdown(f"**[{movie['number']}] {movie['title']}**")
                st.caption(f"{movie['release_date']} · 평점 {movie['rating']:.1f}\n\n{movie['genres']}\n\n감독 {movie['directors']}")


st.set_page_config(page_title="2026 영화 안내",    # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 안내")  # 화면 맨 위 제목
st.caption("검색된 영화만 근거로 답하고, 문장마다 근거 번호와 근거 영화 카드를 보여 줍니다.")

with st.spinner("영화 검색을 준비하고 있습니다"):  # 처음 한 번만 오래 걸립니다
    load_answer()

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("2026년 개봉 영화에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_reply(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 크리스토퍼 놀란이 감독한 영화는 어떤 이야기야?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 질문을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 질문 말풍선
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            reply = make_reply(st.session_state.messages)
        show_reply(reply)  # 답 말풍선과 근거 영화 카드, 확인 불가 안내
    st.session_state.messages.append({"role": "assistant", **reply})  # 카드 정보도 기록에 더해 다음 화면에 다시 보입니다

st.caption(NOTICE)  # 화면 아래 TMDB 고지(지우지 않음)

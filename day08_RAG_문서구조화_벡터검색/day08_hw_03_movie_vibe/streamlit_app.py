"""Streamlit 대화 화면: 6단계 추천 함수로 2026년 개봉 영화를 찾아 추천합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st
from dotenv import load_dotenv

from step6_recommend import recommend

load_dotenv()  # 위쪽 폴더로 올라가며 8일차 폴더의 .env 를 찾아 키를 읽습니다

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


def make_reply(messages):
    """마지막 질문을 추천 함수에 넘겨 추천 답, 뽑은 조건, 찾은 영화를 돌려받습니다."""
    return recommend(messages[-1]["content"])


def show_reply(result):
    """답 말풍선 안에 뽑은 조건, 추천 답, 영화 카드를 그립니다."""
    condition = result["condition"]
    genres = ", ".join(condition["genres"]) or "제한 없음"
    months = "·".join(str(m) for m in condition["months"])
    months = f"{months}월" if months else "제한 없음"
    rating = condition["min_rating"]
    rating = "제한 없음" if rating is None else f"{rating}점 이상"
    st.caption(f"장르: {genres} | 개봉 월: {months} | 평점: {rating}")

    st.markdown(result["answer"])

    if result["movies"]:
        st.markdown(f"**찾은 영화 {len(result['movies'])}편**")
    for movie in result["movies"]:
        with st.container(border=True):
            st.markdown(f"**{movie['title']}**")
            st.caption(f"개봉일 {movie['release_date']} | {', '.join(movie['genres'])} "
                       f"| 평점 {movie['rating']:.1f}")
            overview = movie["overview"]
            st.write(overview[:100] + "…" if len(overview) > 100 else overview)


st.set_page_config(page_title="2026 영화 찾기",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/movie:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 찾기")
st.caption("모은 2026년 개봉작에서 찾아 추천합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("보고 싶은 영화의 이야기와 조건을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_reply(message["result"])

question = st.chat_input("예: 봄에 개봉한 로맨스 영화 추천해 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            result = make_reply(st.session_state.messages)
        show_reply(result)
    st.session_state.messages.append({"role": "assistant", "result": result})

st.divider()
st.caption(f"데이터 출처: TMDB. {NOTICE}")

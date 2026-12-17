"""Streamlit 화면과 저장된 면접 세션을 연결한다."""

import os
from datetime import datetime

import streamlit as st

from interview_graph import create_session, get_graph, list_sessions, load_env, invoke_session

def session_label(session: dict, state: dict) -> str:
    interviewer = session["interviewer"] or state.get("interviewer") or "면접관 미선택"
    round_number = state.get("round", 0)
    created_at = datetime.fromisoformat(session["created_at"]).astimezone().strftime("%Y-%m-%d %H:%M")
    return (
        f"{session['company']} · {session['job']} · {interviewer} · "
        f"라운드 {round_number}/5 · {created_at}"
    )


load_env()
st.set_page_config(page_title="면접 롤플레잉", page_icon=":material/record_voice_over:")
st.title("면접 롤플레잉")
st.caption("회사와 직무를 정해 새 면접을 시작하거나, 저장된 세션을 골라 이어 하세요.")

missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]
if missing:
    st.warning(f"저장소 맨 위 .env에 {', '.join(missing)}를 설정하고 앱을 다시 켜세요.")
    st.stop()

st.session_state.setdefault("active_thread_id", "")

with st.sidebar:
    st.header("면접 세션")
    company = st.text_input("회사", key="new_company")
    job = st.text_input("직무", key="new_job")
    if st.button("새 세션 열기"):
        if not company.strip() or not job.strip():
            st.warning("회사와 직무를 모두 입력하세요.")
        else:
            thread_id = create_session(company.strip(), job.strip())
            st.session_state.active_thread_id = thread_id
            st.rerun()

    sessions = list_sessions()[::-1]
    session_states = {}
    if sessions:
        graph = get_graph()
        for session in sessions:
            config = {"configurable": {"thread_id": session["thread_id"]}}
            session_states[session["thread_id"]] = graph.get_state(config).values

        thread_ids = [session["thread_id"] for session in sessions]
        if st.session_state.active_thread_id not in thread_ids:
            st.session_state.active_thread_id = thread_ids[0]
        sessions_by_id = {session["thread_id"]: session for session in sessions}

        st.selectbox(
            "저장된 세션",
            options=thread_ids,
            format_func=lambda thread_id: session_label(
                sessions_by_id[thread_id], session_states[thread_id]
            ),
            key="active_thread_id",
        )
    else:
        st.caption("저장된 세션이 없습니다.")

active_thread_id = st.session_state.active_thread_id
if not active_thread_id:
    with st.chat_message("assistant"):
        st.markdown("사이드바에서 회사와 직무를 입력해 새 세션을 열어 주세요.")
    st.stop()

session_by_id = {session["thread_id"]: session for session in sessions}
selected_session = session_by_id[active_thread_id]
selected_state = session_states[active_thread_id]

st.subheader(f"{selected_session['company']} · {selected_session['job']}")
interviewer = selected_session["interviewer"] or selected_state.get("interviewer") or "선택 전"
st.caption(f"면접관: {interviewer}")
scores = selected_state.get("scores", [])
round_number = selected_state.get("round", 0)
col_round, col_scores, col_total = st.columns(3)
col_round.metric("라운드", f"{round_number}/5")
col_scores.metric("라운드 점수", ", ".join(map(str, scores)) if scores else "아직 없음")
col_total.metric("총점", str(sum(scores)))

messages = selected_state.get("messages", [])
if not messages:
    with st.chat_message("assistant"):
        st.markdown("기술, 인성, 압박 면접관 중 하나를 골라 면접을 시작하세요.")

for message in messages:
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

question = st.chat_input("예: 압박 면접으로 시작해 줘")
if question:
    with st.spinner("면접 그래프를 실행하고 있습니다"):
        invoke_session(active_thread_id, question)
    st.rerun()

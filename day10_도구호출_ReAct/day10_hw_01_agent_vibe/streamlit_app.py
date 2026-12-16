"""4단계 에이전트와 이어서 대화하는 Streamlit 화면입니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import re

import streamlit as st

from agent import invoke_agent


def make_reply(agent_messages, question):
    """에이전트의 전체 대화 기록 뒤에 질문을 붙여 실행합니다."""
    result = invoke_agent(agent_messages + [{"role": "user", "content": question}])
    return result["messages"]


def collect_reply(turn_messages):
    """이번 차례의 답, 영상 주소, 도구 호출과 결과를 모읍니다."""
    answer = ""
    tool_results = {
        message.tool_call_id: message.content
        for message in turn_messages
        if message.type == "tool"
    }
    tools = []
    video_urls = []

    for message in turn_messages:
        if message.type == "ai" and message.tool_calls:
            for call in message.tool_calls:
                result = tool_results.get(call["id"], "결과를 받지 못했습니다.")
                tools.append(
                    {"name": call["name"], "args": call["args"], "result": result}
                )
                if call["name"] == "search_youtube_videos":
                    video_urls.extend(
                        re.findall(
                            r"주소:\s*(https://www\.youtube\.com/watch\?v=[\w-]+)",
                            result,
                        )
                    )
        elif message.type == "ai" and message.content:
            answer = message.content

    return answer, list(dict.fromkeys(video_urls)), tools


def show_assistant_content(message):
    """답변 말풍선 안에 답, 영상, 도구 내역을 표시합니다."""
    st.markdown(message["content"])

    if message["videos"]:
        with st.expander(f"찾은 영상 ({len(message['videos'])})", expanded=True):
            for url in message["videos"]:
                st.video(url)

    if message["tools"]:
        with st.expander("사용한 도구"):
            for index, item in enumerate(message["tools"], start=1):
                st.markdown(f"**{index}. {item['name']}**")
                st.json(item["args"])
                st.text(item["result"])


st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
st.title("내 일정과 공부 도우미")
st.caption("공휴일, 할 일, 공부할 영상을 찾아주는 에이전트입니다.")

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []  # 에이전트가 돌려준 전체 메시지 기록
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # 화면에 다시 그릴 질문과 답변

with st.chat_message("assistant"):
    st.markdown("공휴일, 할 일, 공부할 영상을 물으면 답합니다.")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_assistant_content(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            previous_messages = st.session_state.agent_messages
            all_messages = make_reply(previous_messages, question)

        turn_messages = all_messages[len(previous_messages):]
        answer, videos, tools = collect_reply(turn_messages)
        st.session_state.agent_messages = all_messages
        assistant_message = {
            "role": "assistant",
            "content": answer,
            "videos": videos,
            "tools": tools,
        }
        st.session_state.chat_history.append(assistant_message)
        show_assistant_content(assistant_message)

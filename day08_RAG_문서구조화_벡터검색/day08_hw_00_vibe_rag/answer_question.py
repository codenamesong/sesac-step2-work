"""검색된 안내서 청크만 근거로 답하고 원본 쪽을 붙입니다."""

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
import streamlit as st

from search_chunks import search_chunks
from store_chunks import create_vector_store

SYSTEM_PROMPT = """너는 청년 복지서비스 안내서에 근거해 답하는 도우미다.
참고 자료에 있는 내용만 근거로 답하고, 그 밖의 정보는 추측하지 않는다.
답을 뒷받침하는 자료의 [원본 N쪽] 표기를 근거로 사용한다.
자료에서 답을 확인할 수 없으면 '안내서에서 확인할 수 없습니다.'라고 답하고 근거는 '없음'으로 표시한다.
그 경우 검색된 자료의 쪽 번호를 근거로 붙이지 않는다.
한국어로 간결하게, 아래 형식으로 답한다.
답변: 답 내용
근거: 원본 N쪽 또는 없음"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "질문:\n{question}\n\n참고 자료:\n{context}"),
    ]
)


@st.cache_resource
def get_vector_store():
    """앱이 실행되는 동안 Chroma와 임베딩 객체를 재사용합니다."""
    return create_vector_store()


@st.cache_resource
def get_answer_model():
    """앱이 실행되는 동안 Solar 채팅 모델을 재사용합니다."""
    load_dotenv()
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )


def answer_question(question, section=None):
    """질문을 검색하고 검색된 청크만 근거로 답을 만듭니다."""
    vector_store = get_vector_store()
    matches = search_chunks(vector_store, question, section=section)
    if not matches:
        return "답변: 안내서에서 확인할 수 없습니다.\n근거: 없음"

    context = "\n\n".join(
        f"[자료 {rank} | 원본 {document.metadata['page']}쪽 | "
        f"{document.metadata['section']}]\n{document.page_content}"
        for rank, (document, _similarity) in enumerate(matches, start=1)
    )

    response = (ANSWER_PROMPT | get_answer_model()).invoke(
        {"question": question, "context": context}
    )
    if "안내서에서 확인할 수 없습니다." in response.content:
        return "답변: 안내서에서 확인할 수 없습니다.\n근거: 없음"
    return response.content


def main():
    question = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"
    print(answer_question(question))


if __name__ == "__main__":
    main()

"""검색된 영화만 근거로, 근거 번호를 붙여 답합니다."""

from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from vector_store import get_vector_store, semantic_search

NO_ANSWER = "제공된 영화 정보로는 확인할 수 없습니다."

SYSTEM_PROMPT = f"""[역할]
당신은 2026년 개봉 영화 질문에 답하는 도우미입니다.

[규칙]
- 아래 사람 메시지의 <영화 정보>에 적힌 내용만 근거로 답합니다. 알고 있는 지식을 더하지 않습니다.
- 질문과 관계없는 영화 정보는 쓰지 않습니다.
- 질문에 답할 내용이 <영화 정보>에 없으면 "{NO_ANSWER}" 한 문장만 답합니다.

[출력 형식]
- 한국어로 3문장 이내로 답합니다.
- 문장마다 끝에 근거 영화의 번호를 붙입니다. 예: 감독은 홍길동입니다 [1].
- 확인할 수 없다는 문장에는 번호를 붙이지 않습니다."""

HUMAN_PROMPT = """<영화 정보>
{context}
</영화 정보>

질문: {question}"""


def grounded_answer(question, documents):
    """documents 순서대로 [1], [2] ... 번호를 붙여 답합니다."""
    context = "\n\n".join(
        f"[{number}]\n{doc.page_content}"
        for number, doc in enumerate(documents, start=1)
    )
    chain = (
        ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
        )
        | ChatUpstage(model="solar-mini-4-5", temperature=0)
        | StrOutputParser()
    )
    answer = chain.invoke({"context": context, "question": question}).strip()
    return {"answer": answer, "documents": documents}


@lru_cache(maxsize=1)
def _store():
    return get_vector_store()


def rag_answer(question):
    """의미 검색 상위 3편을 근거로 답합니다."""
    documents = [doc for doc, _ in semantic_search(_store(), question, k=3)]
    return grounded_answer(question, documents)


if __name__ == "__main__":
    for question in [
        "오디세이는 누가 감독했고 어떤 내용이야?",
        "타이타닉의 줄거리를 알려줘",
    ]:
        print(f"질문: {question}")
        print(rag_answer(question))
        print()

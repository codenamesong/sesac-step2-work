"""11일차 면접 롤플레잉 그래프와 SQLite 세션 저장."""

import os
import json
import sqlite3
import uuid
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import dotenv_values
from langchain_core.decisions import Choice
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_typesafe import TypeSafeClassifier
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "checkpoint.db"

INTENT = Choice(
    instructions="사용자의 한 문장을 아래 네 유형 중 가장 잘 맞는 하나로 분류한다.",
    criteria={
        "면접관 선택": "기술, 인성, 압박 면접관 가운데 하나를 고르거나 바꾸고 싶다는 말",
        "면접 답변": "면접 질문에 대한 답변. 짧은 답이나 잘 모르겠다는 답도 포함한다",
        "잡담": "면접관 선택이나 면접 답변, 결과 요청이 아닌 일상 대화",
        "결과 요청": "진행 라운드, 점수 또는 결과 리포트를 보여 달라는 말",
    },
)

INTERVIEWER = Choice(
    instructions="사용자가 요청한 면접관 유형을 가장 잘 나타내는 하나를 고른다.",
    criteria={
        "기술": "기술 지식과 문제 해결 방식을 중심으로 묻는 면접관",
        "인성": "협업, 경험, 태도를 중심으로 묻는 면접관",
        "압박": "날카롭고 도전적인 방식으로 묻는 면접관",
    },
)


class QuestionResult(BaseModel):
    question: str = Field(description="지원자에게 할 면접 질문 하나")


class GradeResult(BaseModel):
    score: int = Field(ge=1, le=5, description="답변 점수 1~5")
    good_point: str = Field(description="답변에서 잘한 점")
    improvement: str = Field(description="답변의 구체적인 고칠 점")


class DemoAnswerResult(BaseModel):
    answer: str = Field(description="생성된 면접 질문에 맞는 가상의 예시 답변")


class ReportResult(BaseModel):
    strengths: str = Field(description="면접에서 드러난 강점 요약")
    weaknesses: str = Field(description="보완할 약점 요약")
    next_practice: str = Field(description="다음에 연습할 구체적인 내용")


class FeedbackRecord(TypedDict):
    round: int
    question: str
    answer: str
    score: int
    good_point: str
    improvement: str


class State(TypedDict):
    messages: Annotated[list, add_messages]
    company: str
    job: str
    interviewer: str
    intent: str
    intent_probabilities: dict[str, float]
    interviewer_probabilities: dict[str, float]
    round: int
    current_question: str
    question_history: list[str]
    scores: list[int]
    feedback_history: list[FeedbackRecord]
    total_score: int
    report: dict[str, str]
    last_node: str
    node_trace: list[str]


def load_env() -> None:
    """이 파일에서 위로 올라가 저장소 맨 위의 .env를 읽는다."""
    folders = [HERE, *HERE.parents]
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    nearest = [folder for folder in folders if (folder / ".env").is_file()]
    for folder in (tops or nearest)[:1]:
        for key, value in dotenv_values(folder / ".env").items():
            if value:
                os.environ[key] = value


def open_database() -> sqlite3.Connection:
    """체크포인터와 세션 목록이 함께 쓸 SQLite 연결을 연다."""
    connection = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS interview_sessions (
            thread_id TEXT PRIMARY KEY,
            company TEXT NOT NULL,
            job TEXT NOT NULL,
            interviewer TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )"""
    )
    connection.commit()
    return connection


def create_session(company: str, job: str) -> str:
    """세션 목록에 새 세션을 추가하고 고유한 thread_id를 돌려준다."""
    thread_id = uuid.uuid4().hex
    connection = open_database()
    try:
        connection.execute(
            "INSERT INTO interview_sessions (thread_id, company, job, interviewer, created_at) VALUES (?, ?, ?, '', ?)",
            (thread_id, company, job, datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        connection.commit()
    finally:
        connection.close()
    return thread_id


def list_sessions() -> list[dict]:
    """저장된 세션의 목록 정보를 만든 시각 순으로 돌려준다."""
    connection = open_database()
    try:
        rows = connection.execute(
            "SELECT thread_id, company, job, interviewer, created_at FROM interview_sessions ORDER BY created_at, thread_id"
        ).fetchall()
    finally:
        connection.close()
    columns = ("thread_id", "company", "job", "interviewer", "created_at")
    return [dict(zip(columns, row)) for row in rows]


def get_session(thread_id: str) -> dict:
    """thread_id에 해당하는 목록 행을 읽는다."""
    connection = open_database()
    try:
        row = connection.execute(
            "SELECT thread_id, company, job, interviewer, created_at FROM interview_sessions WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise KeyError(f"세션을 찾을 수 없습니다: {thread_id}")
    columns = ("thread_id", "company", "job", "interviewer", "created_at")
    return dict(zip(columns, row))


def update_session_interviewer(thread_id: str, interviewer: str) -> None:
    """그래프에서 선택한 면접관을 세션 목록에 기록한다."""
    connection = open_database()
    try:
        connection.execute(
            "UPDATE interview_sessions SET interviewer = ? WHERE thread_id = ?",
            (interviewer, thread_id),
        )
        connection.commit()
    finally:
        connection.close()


def initial_state(company: str, job: str, user_text: str) -> State:
    """새 세션 첫 실행에 넘길 State를 만든다."""
    return {
        "messages": [HumanMessage(content=user_text)],
        "company": company,
        "job": job,
        "interviewer": "",
        "intent": "",
        "intent_probabilities": {},
        "interviewer_probabilities": {},
        "round": 0,
        "current_question": "",
        "question_history": [],
        "scores": [],
        "feedback_history": [],
        "total_score": 0,
        "report": {},
        "last_node": "",
        "node_trace": [],
    }


def read_saved_state(thread_id: str) -> dict:
    """새 SQLite 연결로 thread_id의 마지막 체크포인트를 읽는다."""
    connection = open_database()
    try:
        checkpointer = SqliteSaver(connection)
        checkpointer.setup()
        graph = build_graph(checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        return graph.get_state(config).values
    finally:
        connection.close()


@lru_cache(maxsize=1)
def get_classifier() -> TypeSafeClassifier:
    """Jev 분류기를 만든다. 키 값은 출력하지 않는다."""
    load_env()
    api_key = os.getenv("TIMELY_API_KEY")
    if not api_key:
        raise RuntimeError("저장소 맨 위 .env에 TIMELY_API_KEY를 설정해 주세요.")
    os.environ["TYPESAFE_BASE_URL"] = "https://api.timelyrouter.ai"
    return TypeSafeClassifier(model="jev", api_key=api_key)


@lru_cache(maxsize=1)
def get_solar() -> ChatUpstage:
    """Solar 구조화 출력 모델을 만든다. 키 값은 출력하지 않는다."""
    load_env()
    api_key = os.getenv("UPSTAGE_API_KEY")
    if not api_key:
        raise RuntimeError("저장소 맨 위 .env에 UPSTAGE_API_KEY를 설정해 주세요.")
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
        api_key=api_key,
    )


def classify_intent(state: State) -> dict:
    """최근 사용자 말을 네 유형 중 하나로 분류한다."""
    user_text = state["messages"][-1].content
    result = get_classifier().invoke(
        {"state": user_text, "questions": {"유형": INTENT}}
    ).answers["유형"]
    return {
        "intent": result.choice,
        "intent_probabilities": dict(result.probabilities),
        "last_node": "classify_intent",
        "node_trace": state["node_trace"] + ["classify_intent"],
    }


def route_by_intent(state: State) -> str:
    """분류된 유형에 맞는 다음 노드 이름을 돌려준다."""
    if state["intent"] == "면접관 선택":
        return "interviewer_locked" if state["interviewer"] else "select_interviewer"
    if state["intent"] == "면접 답변":
        return "interview_complete" if len(state["scores"]) >= 5 else "score_answer"
    return {
        "잡담": "small_talk_placeholder",
        "결과 요청": "make_report",
    }[state["intent"]]


def select_interviewer(state: State) -> dict:
    """요청에서 기술·인성·압박 면접관 하나를 고른다."""
    user_text = state["messages"][-1].content
    result = get_classifier().invoke(
        {"state": user_text, "questions": {"면접관": INTERVIEWER}}
    ).answers["면접관"]
    return {
        "interviewer": result.choice,
        "interviewer_probabilities": dict(result.probabilities),
        "last_node": "select_interviewer",
        "node_trace": state["node_trace"] + ["select_interviewer"],
    }


def ask_question(state: State) -> dict:
    """회사·직무·면접관에 맞는 다음 질문 하나를 만든다."""
    round_focus = {
        1: "직무에 관련된 핵심 경험이나 기본 접근",
        2: "문제 원인 진단과 근거·지표",
        3: "설계 선택의 대안과 트레이드오프",
        4: "실패·예외 상황과 복구 방법",
        5: "검증 방법·성과 지표·향후 개선",
    }
    interviewer_styles = {
        "기술": "기술 지식, 설계 선택, 문제 해결 과정을 깊게 확인한다",
        "인성": "협업, 경험, 태도와 배운 점을 묻는다",
        "압박": "날카롭고 도전적인 질문을 하되 모욕하거나 사실을 지어내지 않는다",
    }
    previous_questions = "\n".join(
        f"- {question}" for question in state["question_history"]
    ) or "(아직 없음)"
    round_number = state["round"] + 1
    result = get_solar().with_structured_output(QuestionResult).invoke(
        [
            SystemMessage(
                content=(
                    "[역할] 너는 지원자를 면접하는 면접관이다. "
                    f"면접관 관점과 말투는 {state['interviewer']}이다: "
                    f"{interviewer_styles[state['interviewer']]}\n"
                    "[배경] 아래 회사와 직무에 지원한 신입 지원자와 면접 중이다.\n"
                    "[규칙] 한 번에 질문 하나만 한다. 직무와 라운드에 맞추고, "
                    "이번 라운드 초점에 맞춰 이전 질문과 주제나 의도가 겹치지 않게 한다. "
                    "회사에 관한 확인되지 않은 사실을 지어내지 않는다.\n"
                    "[출력 형식] question 필드에 질문 한 문장만 넣는다."
                )
            ),
            HumanMessage(
                content=(
                    f"회사: {state['company']}\n직무: {state['job']}\n"
                    f"라운드: {round_number}/5\n이번 라운드 초점: {round_focus[round_number]}\n"
                    f"이전 질문:\n{previous_questions}"
                )
            ),
        ]
    )
    return {
        "current_question": result.question,
        "question_history": state["question_history"] + [result.question],
        "messages": [AIMessage(content=result.question)],
        "last_node": "ask_question",
        "node_trace": state["node_trace"] + ["ask_question"],
    }


def score_answer(state: State) -> dict:
    """현재 질문에 대한 답을 Solar 구조화 출력으로 채점한다."""
    answer = state["messages"][-1].content
    result = get_solar().with_structured_output(GradeResult).invoke(
        [
            SystemMessage(
                content=(
                    "[역할] 너는 신입 지원자를 공정하게 평가하는 면접관이다.\n"
                    "[배경] 지원자의 회사·직무·면접관 관점과 현재 질문에 맞춰 답을 평가한다.\n"
                    "[규칙] 질문 관련성, 구체성, 논리성을 종합해 1~5점을 준다. "
                    "1점은 질문에 실질적으로 답하지 않은 경우, 3점은 관련은 있으나 "
                    "설명이나 근거가 부족한 경우, 5점은 질문에 직접 답하면서 구체적인 "
                    "근거와 결과를 설명한 경우다. 2점과 4점은 그 사이로 평가한다. "
                    "답변에 없는 경험이나 근거를 만들어내지 않는다. "
                    "잘 모르겠다는 답도 그대로 평가하고, 잘한 점과 고칠 점은 실제 답의 "
                    "내용을 짚어 쓴다.\n"
                    "[출력 형식] score(1~5 정수), good_point, improvement를 반환한다."
                )
            ),
            HumanMessage(
                content=(
                    f"회사: {state['company']}\n직무: {state['job']}\n"
                    f"면접관: {state['interviewer']}\n"
                    f"면접 질문: {state['current_question']}\n지원자 답변: {answer}"
                )
            ),
        ]
    )
    round_number = len(state["scores"]) + 1
    feedback: FeedbackRecord = {
        "round": round_number,
        "question": state["current_question"],
        "answer": answer,
        "score": result.score,
        "good_point": result.good_point,
        "improvement": result.improvement,
    }
    return {
        "round": round_number,
        "scores": state["scores"] + [result.score],
        "feedback_history": state["feedback_history"] + [feedback],
        "messages": [
            AIMessage(
                content=(
                    f"점수: {result.score}/5\n잘한 점: {result.good_point}\n"
                    f"고칠 점: {result.improvement}"
                )
            )
        ],
        "last_node": "score_answer",
        "node_trace": state["node_trace"] + ["score_answer"],
    }


def route_after_score(state: State) -> str:
    """다섯 번째 채점 뒤에는 리포트, 그 전에는 다음 질문으로 보낸다."""
    return "make_report" if len(state["scores"]) >= 5 else "ask_question"


def make_report(state: State) -> dict:
    """총점은 코드로 계산하고 리포트 문장은 Solar 구조화 출력으로 만든다."""
    completed_rounds = len(state["scores"])
    total_score = sum(state["scores"])
    is_complete = completed_rounds >= 5
    report_result = get_solar().with_structured_output(ReportResult).invoke(
        [
            SystemMessage(
                content=(
                    "당신은 면접 연습 결과를 요약한다. 입력에 있는 질문·답변·점수·피드백만 근거로 "
                    "강점, 약점, 다음에 연습할 것을 한국어로 구체적으로 작성한다. "
                    "점수 합계를 계산하거나 새 점수를 만들지 않는다. "
                    "아직 5라운드 전이면 완료된 라운드만으로 진행 중 상태를 요약한다. "
                    "점수가 없으면 평가할 자료가 아직 없다고 분명히 말한다."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "company": state["company"],
                        "job": state["job"],
                        "completed_rounds": completed_rounds,
                        "is_complete": is_complete,
                        "feedback_history": state["feedback_history"],
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    report = report_result.model_dump()
    if is_complete:
        heading = f"최종 결과 리포트 · 총점 {total_score}/25"
    else:
        heading = f"진행 중 리포트 · {completed_rounds}/5라운드 · 현재 점수 {total_score}점"
    message = (
        f"{heading}\n강점: {report['strengths']}\n약점: {report['weaknesses']}\n"
        f"다음 연습: {report['next_practice']}"
    )
    return {
        "total_score": total_score,
        "report": report,
        "messages": [AIMessage(content=message)],
        "last_node": "make_report",
        "node_trace": state["node_trace"] + ["make_report"],
    }


def interviewer_locked(state: State) -> dict:
    """세션에 정한 면접관은 바꾸지 않고 새 세션을 안내한다."""
    return {
        "messages": [
            AIMessage(
                content=(
                    f"이 세션의 면접관은 이미 '{state['interviewer']}'로 정해져 있어요. "
                    "다른 면접관으로 연습하려면 새 세션을 열어 주세요."
                )
            )
        ],
        "last_node": "interviewer_locked",
        "node_trace": state["node_trace"] + ["interviewer_locked"],
    }


def interview_complete(state: State) -> dict:
    """다섯 라운드가 끝난 뒤 추가 답변을 채점하지 않는다."""
    return {
        "messages": [
            AIMessage(
                content=(
                    "5라운드 면접이 끝났어요. 추가 답변은 채점하지 않습니다. "
                    "다른 면접을 연습하려면 새 세션을 열어 주세요."
                )
            )
        ],
        "last_node": "interview_complete",
        "node_trace": state["node_trace"] + ["interview_complete"],
    }


def create_demo_answer(question: str) -> str:
    """실행 확인용으로 현재 질문에 맞는 가상 예시 답변을 만든다."""
    result = get_solar().with_structured_output(DemoAnswerResult).invoke(
        [
            SystemMessage(
                content=(
                    "너는 실행 확인에 쓸 가상의 면접 답변을 만드는 도우미다. "
                    "질문에 직접 답하고, 직무에 맞는 구체적인 상황·행동·결과를 포함해 "
                    "두세 문장으로 쓴다. 실제 사용자의 경력이라고 주장하지 않는다."
                )
            ),
            HumanMessage(content=f"면접 질문: {question}"),
        ]
    )
    return result.answer


def small_talk_placeholder(state: State) -> dict:
    return {
        "messages": [AIMessage(content="잡담 응답 기능은 다음 단계에서 구현합니다.")],
        "last_node": "small_talk_placeholder",
        "node_trace": state["node_trace"] + ["small_talk_placeholder"],
    }


def build_graph(checkpointer=None):
    """발화 분류·면접 질문·채점·라운드 분기·리포트 노드를 연결한다."""
    builder = StateGraph(State)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("select_interviewer", select_interviewer)
    builder.add_node("ask_question", ask_question)
    builder.add_node("score_answer", score_answer)
    builder.add_node("small_talk_placeholder", small_talk_placeholder)
    builder.add_node("make_report", make_report)
    builder.add_node("interviewer_locked", interviewer_locked)
    builder.add_node("interview_complete", interview_complete)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "select_interviewer": "select_interviewer",
            "score_answer": "score_answer",
            "interviewer_locked": "interviewer_locked",
            "interview_complete": "interview_complete",
            "small_talk_placeholder": "small_talk_placeholder",
            "make_report": "make_report",
        },
    )
    builder.add_conditional_edges(
        "score_answer",
        route_after_score,
        {"ask_question": "ask_question", "make_report": "make_report"},
    )
    builder.add_edge("select_interviewer", "ask_question")
    builder.add_edge("ask_question", END)
    builder.add_edge("small_talk_placeholder", END)
    builder.add_edge("make_report", END)
    builder.add_edge("interviewer_locked", END)
    builder.add_edge("interview_complete", END)
    return builder.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_checkpointer() -> SqliteSaver:
    """이 과제 폴더의 checkpoint.db에 연결된 체크포인터를 만든다."""
    checkpointer = SqliteSaver(open_database())
    checkpointer.setup()
    return checkpointer


@lru_cache(maxsize=1)
def get_graph():
    """SqliteSaver가 연결된 그래프를 한 번 만든다."""
    return build_graph(checkpointer=get_checkpointer())


def invoke_session(thread_id: str, user_text: str) -> dict:
    """새 세션을 시작하거나 같은 thread_id의 상태로 이어서 실행한다."""
    session = get_session(thread_id)
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    saved = graph.get_state(config).values
    if saved:
        graph_input = {"messages": [HumanMessage(content=user_text)]}
    else:
        graph_input = initial_state(session["company"], session["job"], user_text)
    result = graph.invoke(graph_input, config=config)
    if result["interviewer"]:
        update_session_interviewer(thread_id, result["interviewer"])
    return result


def main() -> None:
    """서로 다른 두 세션을 저장하고 하나를 이어 하는 확인 예시."""
    session_ids = [
        create_session("가상 커머스 회사 온새미로", "백엔드 개발자"),
        create_session("가상 게임 회사 별빛게임즈", "데이터 분석가"),
    ]

    for thread_id in session_ids:
        state = invoke_session(thread_id, "압박 면접으로 할래")
        print(f"새 세션: {thread_id} | {state['company']} · {state['job']} · {state['interviewer']}")
        for _ in range(2):
            answer = create_demo_answer(state["current_question"])
            state = invoke_session(thread_id, answer)
        print(f"두 라운드 완료: {thread_id} | 라운드 {state['round']} | 점수 {state['scores']}\n")

    print("새 연결로 읽은 세션 목록과 State:")
    for thread_id in session_ids:
        session = next(item for item in list_sessions() if item["thread_id"] == thread_id)
        state = read_saved_state(thread_id)
        print(
            f"{thread_id}: {session['company']} · {session['job']} · {session['interviewer']} · "
            f"라운드 {state['round']} · 점수 {state['scores']}"
        )

    resumed_id = session_ids[0]
    resumed_state = read_saved_state(resumed_id)
    answer = create_demo_answer(resumed_state["current_question"])
    resumed_state = invoke_session(resumed_id, answer)
    print(f"\n이어 한 세션: {resumed_id} | 라운드 {resumed_state['round']} | 점수 {resumed_state['scores']}")

    print("새 연결로 다시 읽은 두 세션:")
    for thread_id in session_ids:
        session = next(item for item in list_sessions() if item["thread_id"] == thread_id)
        state = read_saved_state(thread_id)
        print(
            f"{thread_id}: {session['company']} · {session['job']} · {session['interviewer']} · "
            f"라운드 {state['round']} · 점수 {state['scores']}"
        )


if __name__ == "__main__":
    main()

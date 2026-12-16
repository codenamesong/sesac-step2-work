"""SQLite에 할 일을 저장하고 조회하는 LangChain 도구입니다."""

import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.tools import tool
from pydantic import BaseModel, Field


DB_PATH = Path(__file__).resolve().parent / "todos.db"


def _validated_date(value: str) -> str | None:
    """YYYY-MM-DD 형식의 실제 날짜면 정규화해 돌려줍니다."""
    text = value.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return None
    try:
        date.fromisoformat(text)
    except ValueError:
        return None
    return text


def _connect():
    """DB를 열고 필요한 테이블을 준비합니다."""
    connection = sqlite3.connect(DB_PATH)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            due_date TEXT NOT NULL
        )
        """
    )
    return connection


class AddTodoInput(BaseModel):
    """할 일 등록 입력값입니다."""

    content: str = Field(description="할 일 내용")
    due_date: str = Field(description="할 날짜(YYYY-MM-DD)")


class ListTodosInput(BaseModel):
    """할 일 조회 입력값입니다."""

    due_date: str | None = Field(
        default=None,
        description="특정 날짜의 할 일을 조회할 때 YYYY-MM-DD로 입력합니다. 생략하면 전체 할 일을 조회합니다.",
    )


@tool(args_schema=AddTodoInput)
def add_todo(content: str, due_date: str) -> str:
    """내용과 날짜가 있는 할 일을 등록합니다. 날짜는 YYYY-MM-DD 형식이어야 합니다."""
    task = content.strip()
    if not task:
        return "할 일 내용이 비어 있습니다. 내용을 입력해 주세요."

    normalized_date = _validated_date(due_date)
    if normalized_date is None:
        return "날짜 형식이나 날짜 값이 올바르지 않습니다. YYYY-MM-DD 형식의 실제 날짜를 입력해 주세요."

    try:
        with closing(_connect()) as connection:
            with connection:
                connection.execute(
                    "INSERT INTO todos (content, due_date) VALUES (?, ?)",
                    (task, normalized_date),
                )
    except sqlite3.Error:
        return "할 일을 저장하지 못했습니다. 저장소를 확인한 뒤 다시 시도해 주세요."
    return f"할 일을 등록했습니다: {normalized_date} {task}"


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """할 일을 조회합니다. due_date를 주면 그 날짜만, 생략하면 전체 할 일을 보여 줍니다."""
    normalized_date = None
    if due_date is not None:
        normalized_date = _validated_date(due_date)
        if normalized_date is None:
            return "날짜 형식이나 날짜 값이 올바르지 않습니다. YYYY-MM-DD 형식의 실제 날짜를 입력해 주세요."

    try:
        with closing(_connect()) as connection:
            if normalized_date is None:
                rows = connection.execute(
                    "SELECT due_date, content FROM todos ORDER BY due_date, id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT due_date, content FROM todos WHERE due_date = ? ORDER BY id",
                    (normalized_date,),
                ).fetchall()
    except sqlite3.Error:
        return "할 일을 조회하지 못했습니다. 저장소를 확인한 뒤 다시 시도해 주세요."

    if not rows:
        if normalized_date is None:
            return "등록된 할 일이 없습니다."
        return f"{normalized_date}에는 등록된 할 일이 없습니다."

    return "\n".join(f"{row_date} {task}" for row_date, task in rows)


if __name__ == "__main__":
    with TemporaryDirectory() as temporary_folder:
        DB_PATH = Path(temporary_folder) / "todos.db"
        checks = [
            ("등록 1", add_todo.invoke({"content": "파이썬 복습", "due_date": "2026-12-17"})),
            ("등록 2", add_todo.invoke({"content": "특일 API 정리", "due_date": "2026-12-25"})),
            ("잘못된 날짜", add_todo.invoke({"content": "날짜 확인", "due_date": "2026-02-30"})),
            ("전체 조회", list_todos.invoke({})),
            ("할 일 없는 날짜 조회", list_todos.invoke({"due_date": "2026-12-24"})),
            ("등록 없이 다시 전체 조회", list_todos.invoke({})),
        ]
        for label, result in checks:
            print(f"--- {label} ---")
            print(result)


"""공휴일·기념일 조회와 날짜까지 남은 날을 세는 도구입니다."""

import re
from datetime import date
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


API_BASE = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"


def _data_go_kr_key():
    """이 파일의 상위 폴더에 있는 .env에서 API 키를 찾습니다."""
    for folder in Path(__file__).resolve().parents:
        env_path = folder / ".env"
        if env_path.is_file():
            key = dotenv_values(env_path).get("DATA_GO_KR_KEY")
            if key:
                return unquote(key.strip())
    return None


def _read_special_days(operation: str, year: int, month: int) -> str:
    """특일 정보 API 응답을 읽어 날짜와 이름을 안내 문장으로 만듭니다."""
    key = _data_go_kr_key()
    if not key:
        return "DATA_GO_KR_KEY를 상위 .env 파일에서 찾을 수 없습니다. API 키 설정을 확인해 주세요."

    try:
        response = requests.get(
            f"{API_BASE}/{operation}",
            params={
                "solYear": year,
                "solMonth": f"{month:02d}",
                "ServiceKey": key,
                "numOfRows": 100,
                "pageNo": 1,
            },
            timeout=10,
        )
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
    except requests.RequestException:
        return "특일 정보 API에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."
    except ElementTree.ParseError:
        return "특일 정보 API 응답을 읽을 수 없습니다. 잠시 후 다시 시도해 주세요."

    result_code = root.findtext("./header/resultCode")
    if result_code != "00":
        result_msg = root.findtext("./header/resultMsg") or "원인을 확인할 수 없습니다."
        return f"특일 정보 API 요청에 실패했습니다. ({result_msg})"

    items = root.findall("./body/items/item")
    if operation == "getRestDeInfo":
        items = [item for item in items if item.findtext("isHoliday") == "Y"]

    if not items:
        kind = "공휴일" if operation == "getRestDeInfo" else "기념일"
        return f"{year}년 {month}월에는 조회된 {kind}이 없습니다."

    lines = []
    for item in items:
        raw_date = item.findtext("locdate", "")
        name = item.findtext("dateName", "이름 없음")
        if re.fullmatch(r"\d{8}", raw_date):
            formatted_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
        else:
            formatted_date = raw_date or "날짜 없음"
        lines.append(f"{formatted_date} {name}")

    return "\n".join(lines)


class MonthInput(BaseModel):
    """연도와 월 입력 범위입니다."""

    year: int = Field(description="조회할 연도(예: 2027)")
    month: int = Field(ge=1, le=12, description="조회할 월(1 이상 12 이하)")


class DateInput(BaseModel):
    """남은 날을 계산할 날짜 입력입니다."""

    target_date: str = Field(description="목표 날짜(YYYY-MM-DD)")


def _month_validation_error(error):
    wrong = {item["loc"][0] for item in error.errors()}
    if "month" in wrong:
        return "월은 1 이상 12 이하 정수로 입력해 주세요."
    return "연도와 월을 정수로 입력해 주세요."


@tool(args_schema=MonthInput)
def find_holidays(year: int, month: int) -> str:
    """해당 연·월의 공휴일 날짜와 이름을 찾습니다. 기념일이 아닌 공휴일을 물을 때 사용합니다."""
    return _read_special_days("getRestDeInfo", year, month)


@tool(args_schema=MonthInput)
def find_anniversaries(year: int, month: int) -> str:
    """해당 연·월의 기념일 조회 결과를 찾습니다. 기념일 정보를 물을 때 사용합니다."""
    return _read_special_days("getAnniversaryInfo", year, month)


find_holidays.handle_validation_error = _month_validation_error
find_anniversaries.handle_validation_error = _month_validation_error


@tool(args_schema=DateInput)
def days_until(target_date: str) -> str:
    """오늘부터 목표 날짜까지 남은 날수를 셉니다. YYYY-MM-DD 형식의 날짜가 필요합니다."""
    text = target_date.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식으로 입력해 주세요."

    try:
        target = date.fromisoformat(text)
    except ValueError:
        return f"{text}은 존재하지 않는 날짜입니다. 날짜를 확인해 주세요."

    remaining = (target - date.today()).days
    if remaining < 0:
        return f"{text}은 이미 지난 날짜입니다."
    return f"오늘부터 {text}까지 {remaining}일 남았습니다."


if __name__ == "__main__":
    checks = [
        ("이번 달 공휴일", find_holidays.invoke({"year": 2026, "month": 12})),
        ("내년 2월 공휴일", find_holidays.invoke({"year": 2027, "month": 2})),
        ("공휴일 없는 달", find_holidays.invoke({"year": 2027, "month": 4})),
        ("기념일", find_anniversaries.invoke({"year": 2027, "month": 4})),
        ("잘못된 월", find_holidays.invoke({"year": 2027, "month": 13})),
        ("지난 날짜", days_until.invoke({"target_date": "2026-12-15"})),
    ]
    for label, result in checks:
        print(f"--- {label} ---")
        print(result)


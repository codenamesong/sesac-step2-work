"""질문 유형별 골든셋 후보를 만들어 outputs/golden_candidates.json 에 저장합니다."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, StylingConfig

from documents import load_documents
from judge import SolarJudge

OUTPUT_PATH = Path(__file__).resolve().parent / "outputs" / "golden_candidates.json"

HANGUL = re.compile("[가-힣]")
COMMON_INPUT = "한국어 한 문장의 짧은 질문. 한 가지만 묻고, 질문에 답을 넣지 않습니다. '이 영화'라고 하지 않습니다. "
COMMON_OUTPUT = "영화 정보에 있는 사실만 담은 한국어 한두 문장의 답."


def info_plan(documents):
    """영화 10편에 감독, 출연, 개봉일, 상영 시간, 평점을 2개씩 묻습니다."""
    attributes = ["감독", "출연 배우", "개봉일", "상영 시간", "평점"]
    return [
        ([doc], f"영화 제목을 넣어 그 영화의 {attributes[i % 5]}만 묻습니다.")
        for i, doc in enumerate(documents[0:10])
    ]


def plot_find_plan(documents):
    return [
        ([doc], "영화 제목, 감독, 배우 이름을 넣지 않고 줄거리의 특징만으로 어떤 영화인지 묻습니다.")
        for doc in documents[10:20]
    ]


def plot_detail_plan(documents):
    return [
        ([doc], "영화 제목을 넣고 줄거리 속 인물, 사건, 배경 가운데 하나를 묻습니다.")
        for doc in documents[20:30]
    ]


def name_plan(documents):
    """영어로만 저장된 감독 5명, 여러 편에 나온 배우 2명, 한글 이름 감독 3명."""
    movies_of = defaultdict(list)
    for doc in documents:
        for role, key in [("감독", "directors"), ("배우", "cast")]:
            for name in doc.metadata[key]:
                movies_of[(role, name)].append(doc)

    english, used = [], set()
    for (role, name), movies in movies_of.items():
        if role == "감독" and not HANGUL.search(name) and name.isascii() and movies[0].id not in used:
            english.append((role, name))
            used.add(movies[0].id)
    actors = sorted(
        (k for k in movies_of if k[0] == "배우" and HANGUL.search(k[1])),
        key=lambda k: -len(movies_of[k]),
    )[:2]
    # 공동 감독처럼 같은 영화를 두 번 묻지 않습니다
    directors = []
    for key, movies in movies_of.items():
        if key[0] == "감독" and HANGUL.search(key[1]) and movies[0].id not in used:
            directors.append(key)
            used.add(movies[0].id)
    directors = directors[:3]

    return [
        (
            movies_of[(role, name)],
            f"'{name}' {role}의 영화가 무엇인지 묻습니다. 이름은 적힌 그대로 쓰고 영화 제목은 넣지 않습니다. "
            "답에는 주어진 영화 제목을 모두 넣습니다.",
        )
        for role, name in english[:5] + actors + directors
    ]


def condition_plan(documents):
    """맞는 영화가 1~3편인 조건 10개: 개봉 월+장르 6개, 원어 3개, 평점 1개."""
    by_month_genre, by_language = defaultdict(list), defaultdict(list)
    for doc in documents:
        by_language[doc.metadata["original_language"]].append(doc)
        for genre in doc.metadata["genres"]:
            by_month_genre[(doc.metadata["release_month"], genre)].append(doc)

    plan, months = [], set()
    for (month, genre), movies in sorted(by_month_genre.items()):
        if 2 <= len(movies) <= 3 and month not in months and len(plan) < 6:
            plan.append((movies, f"{month}월에 개봉한 {genre} 영화"))
            months.add(month)

    languages = sorted(by_language.items(), key=lambda item: -len(item[1]))
    for code, movies in [item for item in languages if len(item[1]) <= 3][:3]:
        plan.append((movies, f"원어 코드가 {code} 인 영화(코드 대신 ko 는 '한국어'처럼 언어 이름으로 씁니다)"))

    for threshold in [8.8, 8.7, 8.6, 8.5, 8.4, 8.3]:
        movies = [d for d in documents if d.metadata["vote_average"] >= threshold]
        if 1 <= len(movies) <= 3:
            chosen = (movies, f"평점 {threshold}점 이상인 영화")
    plan.append(chosen)

    return [
        (
            movies,
            f"질문은 '{condition} 알려줘' 라는 뜻 그대로 묻습니다. 조건을 더하거나 빼거나 바꾸지 않고, "
            "영화 제목, 감독, 배우는 넣지 않습니다. 답에는 다음 영화를 모두 넣습니다: "
            + ", ".join(doc.metadata["title"] for doc in movies),
        )
        for movies, condition in plan
    ]


PLANS = {
    "영화 정보 확인": info_plan,
    "줄거리로 영화 찾기": plot_find_plan,
    "줄거리 내용 묻기": plot_detail_plan,
    "이름으로 영화 찾기": name_plan,
    "조건으로 찾기": condition_plan,
}


def make_golden(judge, documents, instruction):
    synthesizer = Synthesizer(
        model=judge,
        max_concurrent=3,
        filtration_config=FiltrationConfig(critic_model=judge),
        evolution_config=EvolutionConfig(num_evolutions=0),
        styling_config=StylingConfig(
            scenario="사용자가 2026년 개봉 영화를 대화로 물어봅니다.",
            task="영화 정보를 근거로 답하는 도우미를 평가합니다.",
            input_format=COMMON_INPUT + instruction,
            expected_output_format=COMMON_OUTPUT,
        ),
    )
    return synthesizer.generate_goldens_from_contexts(
        contexts=[[doc.page_content for doc in documents]], max_goldens_per_context=1
    )[0]


if __name__ == "__main__":
    all_documents = load_documents()
    judge = SolarJudge()
    rows = []
    for kind, make_plan in PLANS.items():
        for movies, instruction in make_plan(all_documents):
            golden = make_golden(judge, movies, instruction)
            rows.append(
                {
                    "no": len(rows) + 1,
                    "type": kind,
                    "input": golden.input,
                    "expected_output": golden.expected_output,
                    "evidence_ids": [doc.metadata["id"] for doc in movies],
                    "evidence_titles": [doc.metadata["title"] for doc in movies],
                }
            )
            # 중간에 멈춰도 만든 만큼 남도록 한 문항마다 저장합니다
            OUTPUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n후보 {len(rows)}개 -> {OUTPUT_PATH}")
    print("유형별:", dict(Counter(row["type"] for row in rows)))
    print("근거 영화 수:", len({i for row in rows for i in row["evidence_ids"]}))

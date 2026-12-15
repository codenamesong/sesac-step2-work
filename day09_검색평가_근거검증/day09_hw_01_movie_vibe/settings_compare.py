"""검색 설정 4개로 골든셋에 답하게 하고 Jev 로 6지표를 재서 5단계 베이스라인과 견줍니다.

uv run python settings_compare.py          시간 시험(기법 없음, 6문항). 이어서 할 수 있게 저장합니다
uv run python settings_compare.py all      네 설정 모두 답하고 재서 표를 만듭니다(끊겨도 이어서 합니다)
uv run python settings_compare.py report   저장된 점수로 표만 만듭니다
uv run python settings_compare.py final    고른 설정(하이브리드만)을 판사 모델로 다시 재서 5단계 베이스라인과 견줍니다
"""

import sys
import time

import pandas as pd

from answer import NO_ANSWER, grounded_answer
from baseline import (
    ANSWERS_PATH,
    GOLDEN_PATH,
    JEV_SCORES_PATH,
    METRIC_NAMES,
    OUTPUT_DIR,
    SCORES_PATH,
    make_jev_metrics,
    make_metrics,
    read_json,
    score_answers,
    write_json,
)
from hybrid_search import hybrid_search
from judge import SolarJudge
from movie_filter import MovieFilter, describe, make_filter, to_where
from reranker import rerank
from vector_store import get_vector_store, semantic_search

SETTINGS = ["기법 없음", "하이브리드만", "리랭킹만", "둘 다"]
FILTERS_PATH = OUTPUT_DIR / "setting_filters.json"
SUMMARY_PATH = OUTPUT_DIR / "settings_summary.csv"
MOVED = 0.1  # 문항의 6지표 평균이 베이스라인보다 이만큼 넘게 오르거나 내리면 좋아졌다, 나빠졌다고 셉니다
SPLIT = 0.3  # 설정끼리 문항 점수가 이만큼 넘게 갈리면 따로 보여 줍니다

_store = get_vector_store()


def answers_path(setting):
    return OUTPUT_DIR / f"setting_{setting.replace(' ', '')}_answers.json"


def jev_path(setting):
    return OUTPUT_DIR / f"setting_{setting.replace(' ', '')}_jev.json"


def where_for(golden):
    """질문마다 필터를 한 번만 만들어 저장하고, 네 설정이 같은 필터를 씁니다. 맞는 영화가 없으면 None 입니다."""
    filters = read_json(FILTERS_PATH) if FILTERS_PATH.exists() else {}
    key = str(golden["no"])
    if key not in filters:
        filters[key] = make_filter(golden["input"]).model_dump()
        write_json(FILTERS_PATH, filters)
    where = to_where(MovieFilter.model_validate(filters[key]))
    if where and not _store.get(where=where)["ids"]:
        return None
    return where


def search(setting, question, where=None):
    """설정에 따라 상위 3편 Document 를 돌려줍니다."""
    if setting == "기법 없음":
        return [doc for doc, _ in semantic_search(_store, question, 3, where)]
    if setting == "하이브리드만":
        return hybrid_search(question, 3, where)
    if setting == "리랭킹만":
        candidates = [doc for doc, _ in semantic_search(_store, question, 10, where)]
    else:
        candidates = hybrid_search(question, 10, where)
    return [doc for doc, _ in rerank(question, candidates, 3)]


def make_answers(setting, rows=None):
    """골든셋에 답합니다. 저장한 문항은 건너뛰고 문항마다 저장합니다. rows 로 일부 문항만 할 수 있습니다."""
    path = answers_path(setting)
    saved = read_json(path) if path.exists() else []
    done = {row["no"] for row in saved}
    for golden in rows or read_json(GOLDEN_PATH):
        if golden["no"] in done:
            continue
        documents = search(setting, golden["input"], where_for(golden))
        answer = grounded_answer(golden["input"], documents)["answer"]
        retrieved = [{"id": d.metadata["id"], "title": d.metadata["title"], "text": d.page_content} for d in documents]
        saved.append({**golden, "answer": answer, "retrieved": retrieved})
        write_json(path, saved)
    return sorted(saved, key=lambda row: row["no"])


def score(setting, rows=None):
    """Jev 로 6지표를 잽니다. Jev 요청 한도로 빈 칸이 생기면 쉬었다가 그 문항만 다시 잽니다(모두 3번까지)."""
    rows = rows or make_answers(setting)
    metrics = make_jev_metrics()
    for _ in range(3):
        scores = score_answers(rows, metrics, jev_path(setting), 5)  # DeepEval 과 Jev 는 동시에 5개까지
        wanted = {row["no"] for row in rows if row["type"] != "문서 밖"}
        if all(s["score"] is not None for s in scores if s["no"] in wanted) and wanted <= {s["no"] for s in scores}:
            break
        time.sleep(30)
    return scores


def question_scores(scores):
    """문항마다 6지표 평균을 구합니다(점수 없는 칸은 뺍니다)."""
    table = pd.DataFrame(scores)
    table["score"] = pd.to_numeric(table["score"], errors="coerce")
    return table.groupby("no")["score"].mean()


def hits(rows):
    """문서 안 문항 중 근거 영화가 모두 / 하나라도 상위 3편에 든 문항 수입니다."""
    allin = anyin = 0
    for row in rows:
        if row["type"] == "문서 밖":
            continue
        got = {movie["id"] for movie in row["retrieved"]}
        allin += set(row["evidence_ids"]) <= got
        anyin += bool(set(row["evidence_ids"]) & got)
    return allin, anyin


def report():
    golden = {row["no"]: row for row in read_json(GOLDEN_PATH)}
    names = ["5단계 베이스라인(Jev)"] + SETTINGS
    all_rows = {names[0]: read_json(ANSWERS_PATH)}
    all_scores = {names[0]: read_json(JEV_SCORES_PATH)}
    for setting in SETTINGS:
        if jev_path(setting).exists():
            all_rows[setting], all_scores[setting] = read_json(answers_path(setting)), read_json(jev_path(setting))
    names = [name for name in names if name in all_rows]
    pd.options.display.width = 250

    long = pd.concat([pd.DataFrame(all_scores[n]).assign(setting=n) for n in names])
    long["score"] = pd.to_numeric(long["score"], errors="coerce")
    long["type"] = long["no"].map(lambda no: golden[no]["type"])
    means = long.pivot_table(index="setting", columns="metric", values="score")[METRIC_NAMES].loc[names]
    print("\n[1] 6지표 전체 평균(문서 안 47문항, 같은 Jev)\n" + means.round(3).to_string())

    per_question = pd.DataFrame({n: question_scores(all_scores[n]) for n in names})
    types = pd.Series({no: golden[no]["type"] for no in per_question.index})
    print("\n[2] 질문 유형별 6지표 평균\n" + per_question.groupby(types).mean().round(3)[names].to_string())
    means.round(3).to_csv(SUMMARY_PATH, encoding="utf-8-sig")
    long.pivot_table(index=["setting", "type"], columns="metric", values="score")[METRIC_NAMES].round(3).to_csv(
        SUMMARY_PATH.with_name("settings_summary_by_type.csv"), encoding="utf-8-sig"
    )

    print("\n[3] 근거 영화가 상위 3편에 든 문항 수(문서 안 47문항)")
    for n in names:
        allin, anyin = hits(all_rows[n])
        print(f"  {n}: 근거 영화 모두 {allin}문항, 하나라도 {anyin}문항")

    print(f"\n[4] 베이스라인보다 문항의 6지표 평균이 {MOVED} 넘게 오른 / 내린 문항 수")
    for n in names[1:]:
        diff = (per_question[n] - per_question[names[0]]).dropna()
        print(f"  {n}: 좋아짐 {int((diff > MOVED).sum())}, 나빠짐 {int((diff < -MOVED).sum())}, 비슷함 {int((diff.abs() <= MOVED).sum())}")

    if len(names) > 1:
        spread = per_question[names[1:]].max(axis=1) - per_question[names[1:]].min(axis=1)
        wide = spread[spread > SPLIT].sort_values(ascending=False)
        print(f"\n[5] 설정끼리 문항 점수가 {SPLIT} 넘게 갈린 문항: {len(wide)}개")
        for no in wide.index:
            print(f"\n  {no}번 [{golden[no]['type']}] {golden[no]['input']}\n  근거 영화: {golden[no]['evidence_titles']}")
            for n in names[1:]:
                row = next(r for r in all_rows[n] if r["no"] == no)
                titles = ", ".join(m["title"] for m in row["retrieved"])
                print(f"    {n} (점수 {per_question[n][no]:.2f}): {titles}\n      답: {row['answer'].strip()[:150]}")

    print("\n[6] 문서 밖 질문을 확인 불가 문장으로 답했는지")
    for n in names:
        outs = [r for r in all_rows[n] if r["type"] == "문서 밖"]
        print(f"  {n}: " + ", ".join(f"{r['no']}번 {r['answer'].strip() == NO_ANSWER}" for r in outs))
    blank = long["score"].isna().groupby(long["setting"]).sum()
    print("\n점수가 없는 칸:", {n: int(blank[n]) for n in names})


def final(setting="하이브리드만"):
    """고른 설정의 답을 판사 모델로 재서 5단계 베이스라인(판사 모델)과 한 표로 견줍니다."""
    golden = {row["no"]: row for row in read_json(GOLDEN_PATH)}
    rows = make_answers(setting)
    path = OUTPUT_DIR / f"setting_{setting.replace(' ', '')}_judge.json"
    metrics = make_metrics(SolarJudge())
    for _ in range(3):
        scores = score_answers(rows, metrics, path, 3)  # 판사 모델은 요청 한도 때문에 동시에 3개
        if all(s["score"] is not None for s in scores) and len({s["no"] for s in scores}) == 47:
            break
        time.sleep(30)

    both = {"5단계 베이스라인(판사 모델)": read_json(SCORES_PATH), f"{setting}(판사 모델)": scores}
    long = pd.concat([pd.DataFrame(s).assign(setting=name) for name, s in both.items()])
    long["score"] = pd.to_numeric(long["score"], errors="coerce")
    long["type"] = long["no"].map(lambda no: golden[no]["type"])
    pd.options.display.width = 250
    means = long.pivot_table(index="setting", columns="metric", values="score")[METRIC_NAMES].loc[list(both)]
    print("\n6지표 전체 평균(문서 안 47문항, 같은 판사 모델)\n" + means.round(3).to_string())
    per_question = long.groupby(["setting", "no"])["score"].mean().unstack(0)[list(both)]
    types = pd.Series({no: golden[no]["type"] for no in per_question.index})
    print("\n질문 유형별 6지표 평균\n" + per_question.groupby(types).mean().round(3).to_string())
    diff = per_question.iloc[:, 1] - per_question.iloc[:, 0]
    print(f"\n문항의 6지표 평균이 {MOVED} 넘게 오른 문항 {int((diff > MOVED).sum())}, 내린 문항 {int((diff < -MOVED).sum())}")
    print("점수가 없는 칸:", int(long["score"].isna().sum()))
    means.round(3).to_csv(OUTPUT_DIR / "final_comparison.csv", encoding="utf-8-sig")


def time_test():
    golden = read_json(GOLDEN_PATH)
    sample = [golden[i] for i in range(0, 48, 8)]
    print(f"검색 시간(문항당, {len(sample)}문항 평균)")
    for setting in SETTINGS:
        t = time.time()
        for g in sample:
            search(setting, g["input"], where_for(g))
        print(f"  {setting}: {(time.time() - t) / len(sample):.1f}초")
    t = time.time()
    rows = make_answers("기법 없음", sample)
    answer_time = (time.time() - t) / len(sample)
    t = time.time()
    score("기법 없음", rows)
    score_time = (time.time() - t) / len(sample)
    print(f"답 만들기(검색 포함, 기법 없음) 문항당 {answer_time:.1f}초, Jev 6지표 재기 문항당 {score_time:.1f}초")
    print(f"전체 설정 4개 × 문서 안 47문항 Jev 예상: 약 {4 * 47 * score_time / 60:.0f}분 (답 만들기와 검색 시간은 따로)")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "time"
    if command == "all":
        for name in SETTINGS:
            print(f"== {name}: 답 만들기", flush=True)
            make_answers(name)
            print(f"== {name}: Jev 로 재기", flush=True)
            score(name)
        report()
    elif command == "report":
        report()
    elif command == "final":
        final()
    else:
        time_test()

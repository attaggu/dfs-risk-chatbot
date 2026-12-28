"""검색 방식별 성능 비교. 결과는 eval/results.md에 저장한다."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import ROOT
from .generate import hazard_queries
from .search import MODES, Searcher

K = 10
WIDE_K = 30  # 챗봇이 AI로 정리할 때 보는 자료 수
QUERIES = ROOT / "eval" / "queries.json"  # AI가 만든 검색어. 지우면 다시 만든다
LABEL = {"bm25": "키워드(BM25)", "vector": "의미(Chroma)",
         "hybrid": "결합(RRF)", "hybrid_mmr": "결합 + 다양성 재정렬",
         "split_bm25_mmr": "작업별 분할 키워드 + 다양성 재정렬",
         "split_hybrid_mmr": "작업별 분할 결합 + 다양성 재정렬"}


def matches(row, hazard) -> bool:
    return (any(o in row["객체"] for o in hazard["객체"])
            and any(d in (row["물적피해"], row["인적피해"]) or (d == "익사" and d in row["인적피해"])
                    for d in hazard["피해"])
            and ("원인" not in hazard or any(c in row["원인"] for c in hazard["원인"])))


def recall(answers, found, major=False):
    """찾은 정답의 비율. major면 큰 사고로 이어지는 주요 위험만 센다. 셀 정답이 없으면 None."""
    counted = [f for h, f in zip(answers, found) if h["주요"] or not major]
    return sum(counted) / len(counted) if counted else None


def load_queries(cases) -> dict:
    """문제별 AI 검색어. 매번 달라지지 않게 저장해 두고, 없는 문제만 새로 만든다."""
    saved = json.loads(QUERIES.read_text(encoding="utf-8")) if QUERIES.exists() else {}
    new = [c for c in cases if c["id"] not in saved]
    if new:
        with ThreadPoolExecutor(4) as pool:
            saved.update(zip([c["id"] for c in new], pool.map(lambda c: hazard_queries(c["작업내용"]), new)))
        QUERIES.write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return saved


def evaluate(searcher, name, title):
    cases = json.loads((ROOT / "eval" / name).read_text(encoding="utf-8"))
    searcher.search("준비", mode="vector")  # 모델 로딩 시간을 측정에서 뺀다
    corpus = searcher.docs.to_dict("records")
    for c in cases:
        for h in c["정답"]:
            if not any(matches(r, h) for r in corpus):
                print(f"주의: {c['id']} '{h['위험']}'은 데이터에 없음")

    lines = ["| 검색 방식 | 위험 재현율 | 주요 위험 재현율 | 관련 결과 비율 | 평균 응답 |",
             "|---|---|---|---|---|"]
    detail = []
    queries = load_queries(cases)

    def expanded(case, k):
        return searcher.expand(searcher.search(case["작업내용"], k), queries[case["id"]], k)

    methods = {LABEL[m]: (lambda c, m=m: searcher.search(c["작업내용"], K, m)) for m in MODES}
    methods[f"기본 검색, 자료 {WIDE_K}건"] = lambda c: searcher.search(c["작업내용"], WIDE_K)
    methods["AI 쿼리 확장"] = lambda c: expanded(c, K)
    final = f"AI 쿼리 확장, 자료 {WIDE_K}건"
    methods[final] = lambda c: expanded(c, WIDE_K)
    for label, search in methods.items():
        every, major, precision, times = [], [], [], []
        for c in cases:
            start = time.perf_counter()
            rows = search(c).to_dict("records")
            times.append(time.perf_counter() - start)
            found = [any(matches(r, h) for r in rows) for h in c["정답"]]
            every.append(recall(c["정답"], found))
            major.append(recall(c["정답"], found, major=True))
            precision.append(np.mean([any(matches(r, h) for h in c["정답"]) for r in rows]))
            if label == final and not all(found):
                missed = ", ".join(h["위험"] + ("(주요)" if h["주요"] else "") for h, f in zip(c["정답"], found) if not f)
                detail.append(f"- {c['id']} {c['작업내용']} → 누락: {missed}")
        lines.append(f"| {label} | {np.mean(every):.1%} "
                     f"| {np.mean([m for m in major if m is not None]):.1%} | {np.mean(precision):.1%} "
                     f"| {np.mean(times) * 1000:.0f}ms |")
    n = sum(len(c["정답"]) for c in cases)
    report = "\n".join([f"## {title}", "", f"평가 문제 {len(cases)}개, 정답 위험요소 {n}개. 따로 적지 않으면 자료 {K}건 기준이며, 응답 시간에 AI가 검색어를 만드는 시간은 빠져 있다.", "", *lines, "",
                        "### 최종 방식이 놓친 위험", *detail])
    return report


def main():
    searcher = Searcher()
    report = "\n\n".join([evaluate(searcher, "cases.json", "개발용 문제 (방식 선택에 사용)"),
                          evaluate(searcher, "holdout.json", "확인용 문제 (방식 선택에 쓰지 않음)"),
                          evaluate(searcher, "draft.json", "추가 문제 (AI 초안, 검수 전)")])
    (ROOT / "eval" / "results.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

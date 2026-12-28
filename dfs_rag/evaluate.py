"""검색 방식별 성능 비교. 결과는 eval/results.md에 저장한다."""
import json
import time

import numpy as np

from .data import ROOT
from .search import DEFAULT_MODE, MODES, Searcher

K = 10
LABEL = {"bm25": "키워드(BM25)", "vector": "의미(Chroma)",
         "hybrid": "결합(RRF)", "hybrid_mmr": "결합 + 다양성 재정렬",
         "split_bm25_mmr": "작업별 분할 키워드 + 다양성 재정렬",
         "split_hybrid_mmr": "작업별 분할 결합 + 다양성 재정렬"}


def matches(row, hazard) -> bool:
    return (any(o in row["객체"] for o in hazard["객체"])
            and any(d in (row["물적피해"], row["인적피해"]) or (d == "익사" and d in row["인적피해"])
                    for d in hazard["피해"])
            and ("원인" not in hazard or any(c in row["원인"] for c in hazard["원인"])))


def evaluate(searcher, name, title):
    cases = json.loads((ROOT / "eval" / name).read_text(encoding="utf-8"))
    searcher.search("준비", mode="vector")  # 모델 로딩 시간을 측정에서 뺀다
    corpus = searcher.docs.to_dict("records")
    for c in cases:
        for h in c["정답"]:
            if not any(matches(r, h) for r in corpus):
                print(f"주의: {c['id']} '{h['위험']}'은 데이터에 없음")

    lines = ["| 검색 방식 | 위험 재현율@10 | 관련 결과 비율@10 | 평균 응답 |", "|---|---|---|---|"]
    detail = []
    for mode in MODES:
        recall, precision, times = [], [], []
        for c in cases:
            start = time.perf_counter()
            rows = searcher.search(c["작업내용"], K, mode).to_dict("records")
            times.append(time.perf_counter() - start)
            found = [any(matches(r, h) for r in rows) for h in c["정답"]]
            recall.append(np.mean(found))
            precision.append(np.mean([any(matches(r, h) for h in c["정답"]) for r in rows]))
            if mode == DEFAULT_MODE and not all(found):
                missed = ", ".join(h["위험"] for h, f in zip(c["정답"], found) if not f)
                detail.append(f"- {c['id']} {c['작업내용']} → 누락: {missed}")
        lines.append(f"| {LABEL[mode]} | {np.mean(recall):.1%} | {np.mean(precision):.1%} "
                     f"| {np.mean(times) * 1000:.0f}ms |")
    n = sum(len(c["정답"]) for c in cases)
    report = "\n".join([f"## {title}", "", f"평가 문제 {len(cases)}개, 정답 위험요소 {n}개", "", *lines, "",
                        "### 최종 방식이 놓친 위험", *detail])
    return report


def main():
    searcher = Searcher()
    report = "\n\n".join([evaluate(searcher, "cases.json", "개발용 문제 (방식 선택에 사용)"),
                          evaluate(searcher, "holdout.json", "확인용 문제 (방식 선택에 쓰지 않음)")])
    (ROOT / "eval" / "results.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

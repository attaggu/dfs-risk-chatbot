import json

from dfs_rag.data import ROOT, load_documents
from dfs_rag.evaluate import matches, recall

FILES = ["cases.json", "holdout.json", "draft.json"]
NOT_IN_DATA = [("Q14", "화상·화재")]  # 자료에 없어 검색으로 찾을 수 없는 정답. 검수 때 뺄지 정한다


def test_cases_are_unique_and_answerable():
    cases = [c for f in FILES for c in json.loads((ROOT / "eval" / f).read_text(encoding="utf-8"))]
    assert len({c["id"] for c in cases}) == len({c["작업내용"] for c in cases}) == len(cases)
    corpus = load_documents().to_dict("records")
    missing = [(c["id"], h["위험"]) for c in cases for h in c["정답"] if not any(matches(r, h) for r in corpus)]
    assert missing == NOT_IN_DATA


def test_recall_can_count_only_major_hazards():
    answers = [{"위험": "붕괴", "주요": True}, {"위험": "감전", "주요": True}, {"위험": "찔림", "주요": False}]
    assert recall(answers, [True, False, False]) == 1 / 3
    assert recall(answers, [True, False, False], major=True) == 1 / 2
    assert recall(answers[2:], [True], major=True) is None


def test_every_hazard_is_marked_major_or_not():
    for f in FILES:
        for c in json.loads((ROOT / "eval" / f).read_text(encoding="utf-8")):
            assert all(isinstance(h.get("주요"), bool) for h in c["정답"]), c["id"]

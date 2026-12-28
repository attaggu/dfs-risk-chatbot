import math

import numpy as np

from dfs_rag.data import level, load_documents
from dfs_rag.evaluate import matches
from dfs_rag.generate import from_evidence, verify
from dfs_rag.search import mmr, rrf, split_query, tokenize


def test_level():
    assert level("H(4)") == 4
    assert math.isnan(level("없음"))


def test_tokenize_handles_particles():
    assert set(tokenize("굴착")) <= set(tokenize("굴착을 하면서"))
    assert tokenize("!!") == []


def test_documents_are_unique_and_scored():
    docs = load_documents()
    assert docs["id"].is_unique and docs["text"].is_unique
    assert (docs["원인"] != "").all()
    assert docs["위험도"].dropna().between(1, 25).all()


def test_rrf_prefers_items_in_both_rankings():
    assert int(np.argmax(rrf([[0, 1], [2, 1]], 3))) == 1


def test_mmr_avoids_duplicates():
    # 10과 11은 같은 위험, 12는 다른 위험, 13은 관련도가 낮은 후보
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    picked = mmr([10, 11, 12, 13], [1.0, 0.99, 0.9, 0.1], vectors, ["a", "a", "b", "c"], 2)
    assert picked == [10, 12]


def test_matches_needs_object_and_damage():
    row = {"객체": "비계", "물적피해": "", "인적피해": "떨어짐", "원인": "난간 없음"}
    assert matches(row, {"객체": ["비계"], "피해": ["떨어짐"]})
    assert not matches(row, {"객체": ["비계"], "피해": ["붕괴"]})
    assert not matches(row, {"객체": ["비계"], "피해": ["떨어짐"], "원인": ["화기"]})


def test_verify_drops_fabricated_citations():
    items = [{"위험요소": "a", "근거": ["R00001", "R99999"]}, {"위험요소": "b", "근거": ["R99999"]}]
    kept, dropped = verify(items, {"R00001"})
    assert [i["위험요소"] for i in kept] == ["a"] and kept[0]["근거"] == ["R00001"]
    assert dropped == 1


def test_from_evidence_uses_only_source_text():
    docs = load_documents().head(3)
    items = from_evidence(docs)
    assert [i["근거"] for i in items] == [[d] for d in docs["id"]]


def test_split_query():
    assert split_query("굴착 작업") == ["굴착 작업"]
    assert split_query("관을 매설하고, 도로 포장")[1:] == ["관을 매설", "도로 포장"]

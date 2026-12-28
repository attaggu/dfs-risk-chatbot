"""검색: BM25, 의미 검색, 결합(RRF), 작업별 분할 검색, 다양성 재정렬(MMR)."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .data import load_documents
from .store import Embedder, connect, load

# split_*: 입력을 작업별로 나눠 검색, *_mmr: 다양성 재정렬
MODES = ["bm25", "vector", "hybrid", "hybrid_mmr", "split_bm25_mmr", "split_hybrid_mmr"]
DEFAULT_MODE = "split_hybrid_mmr"
POOL = 60       # 재정렬 후보 수
RRF_K = 60      # RRF 논문의 기본값
MMR_LAMBDA = 0.7
# 평가 문제, 짧은 작업명, 무관한 질문의 점수를 비교해 정한 값. 임베딩 모델을 바꾸면 다시 정해야 한다.
MIN_SIMILARITY = 0.845  # 가장 가까운 문서와의 유사도
MIN_COVERAGE = 0.6      # 질문의 2-gram 중 자료에 나오는 비율


def tokenize(text: str) -> list:
    """형태소 분석기 없이 한국어 조사·복합어에 대응하려고 글자 2-gram을 쓴다."""
    tokens = []
    for word in re.findall(r"[가-힣]+|[a-z0-9]+", text.lower()):
        tokens += [word[i:i + 2] for i in range(len(word) - 1)] or [word]
    return tokens


def split_query(query: str) -> list:
    """'A하고 B하면서, C' 같은 긴 입력을 작업별 구절로 나눈다. 첫 항목은 항상 전체 문장이다."""
    parts = re.split(r"[,.\n]|하고|면서|하며|는데|위해|(?<!오)후 ", query)  # '오후 '는 나누지 않는다
    parts = [p.strip() for p in parts if len(tokenize(p)) >= 2]
    return [query, *parts] if len(parts) > 1 else [query]


def rrf(rankings, size: int) -> np.ndarray:
    scores = np.zeros(size)
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            scores[i] += 1 / (RRF_K + rank + 1)
    return scores


def mmr(candidates, relevance, vectors, groups, k, lam=MMR_LAMBDA) -> list:
    """비슷한 위험이 상위를 독점하지 않게 고른다. groups가 같으면 더 비슷하다고 본다."""
    rel = np.asarray(relevance, dtype=float)
    rel = (rel - rel.min()) / (np.ptp(rel) or 1)
    left, chosen = list(range(len(candidates))), []
    while left and len(chosen) < k:
        def score(a):
            sim = max((0.5 * float(vectors[a] @ vectors[b]) + 0.5 * (groups[a] == groups[b])
                       for b in chosen), default=0)
            return lam * rel[a] - (1 - lam) * sim
        best = max(left, key=score)
        chosen.append(best)
        left.remove(best)
    return [candidates[i] for i in chosen]


class Searcher:
    def __init__(self):
        self.docs = load_documents()
        self.collection = load(connect(), self.docs)
        self.embedder = Embedder()
        self.bm25 = BM25Okapi([tokenize(t) for t in self.docs["text"]])
        self.position = {id_: i for i, id_ in enumerate(self.docs["id"])}
        self.groups = list(zip(self.docs["객체"], self.docs["물적피해"], self.docs["인적피해"]))

    def _bm25(self, query) -> list:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:POOL]
        return order[scores[order] > 0].tolist()  # 겹치는 단어가 없는 문서는 뺀다

    def _vector(self, query) -> list:
        found = self.collection.query(query_embeddings=[self.embedder.query(query)], n_results=POOL, include=[])
        return [self.position[id_] for id_ in found["ids"][0]]

    def _stored_vectors(self, order) -> np.ndarray:
        """재정렬용 벡터를 DB에서 꺼낸다. Chroma는 요청 순서를 보장하지 않아 다시 맞춘다."""
        got = self.collection.get(ids=self.docs["id"].iloc[order].tolist(), include=["embeddings"])
        by_id = dict(zip(got["ids"], got["embeddings"]))
        return np.array([by_id[id_] for id_ in self.docs["id"].iloc[order]])

    def search(self, query: str, k: int = 10, mode: str = DEFAULT_MODE):
        if mode not in MODES:
            raise ValueError(f"알 수 없는 검색 방식: {mode}")
        if not query.strip():
            return self.docs.iloc[[]]
        rankings = []
        for q in split_query(query) if mode.startswith("split_") else [query]:
            if "bm25" in mode or "hybrid" in mode:
                rankings.append(self._bm25(q))
            if "vector" in mode or "hybrid" in mode:
                rankings.append(self._vector(q))
        scores = rrf(rankings, len(self.docs))
        order = np.argsort(-scores, kind="stable")[:POOL]
        order = order[scores[order] > 0].tolist()
        if order and mode.endswith("_mmr"):
            order = mmr(order, scores[order], self._stored_vectors(order), [self.groups[i] for i in order], k)
        return self.docs.iloc[order[:k]]

    def _similarity(self, query) -> float:
        found = self.collection.query(query_embeddings=[self.embedder.query(query)], n_results=1,
                                      include=["distances"])
        return 1 - found["distances"][0][0]

    def _is_work(self, query) -> bool:
        """작업 내용으로 볼 수 있는지. 정상 작업을 놓치지 않으려고 두 기준을 모두 못 넘을 때만 아니라고 본다."""
        tokens = set(tokenize(query))
        if not tokens:
            return False
        coverage = sum(t in self.bm25.idf for t in tokens) / len(tokens)
        return coverage >= MIN_COVERAGE or self._similarity(query) >= MIN_SIMILARITY

    def context(self, query: str, history) -> list:
        """후속 질문이 이어받는 앞의 입력. 가장 최근 작업부터이며, 새 작업을 물으면 비어 있다."""
        if self._similarity(query) >= MIN_SIMILARITY:
            return []
        start = next((i for i in reversed(range(len(history))) if self._is_work(history[i])), None)
        return [] if start is None else list(history[start:])

    def search_chat(self, query: str, history=(), k: int = 10):
        """대화용 검색. 새 작업이면 그 작업만, 후속 질문이면 앞의 작업까지 넣어 찾는다."""
        alone = self.search(query, k) if self._is_work(query) else self.docs.iloc[[]]
        previous = self.context(query, history)
        if not previous:
            return alone
        # '맨홀'(새 작업)과 '야간에 하면?'(후속 질문)은 점수로 구분되지 않아 절반씩 담는다
        half = alone.index[:k // 2].tolist()
        joined = self.search(f"{previous[0]} {query}", k).index
        return self.docs.loc[(half + [i for i in joined if i not in half])[:k]]

    def expand(self, base, queries, k: int = 10):
        """입력 문장의 검색 결과(base)와 검색어별 결과를 한 건씩 번갈아 담는다. 한 위험이 자리를 독점하지 않는다."""
        lists = [base.index.tolist(), *(self.search(q, k).index.tolist() for q in queries)]
        turns = [ranked[i] for i in range(k) for ranked in lists if i < len(ranked)]
        return self.docs.loc[list(dict.fromkeys(turns))[:k]]

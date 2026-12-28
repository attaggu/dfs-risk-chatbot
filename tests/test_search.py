"""실제 색인과 임베딩 모델로 대화 검색을 확인한다."""
import pytest

from dfs_rag.search import Searcher, split_query

GIRDER = "교량 거더를 크레인으로 들어 올려 교각 위에 거치"
MANHOLE = "맨홀 안에서 방수 도장 작업"


@pytest.fixture(scope="module")
def searcher():
    return Searcher()


def ids(docs):
    return docs["id"].tolist()


def test_afternoon_is_not_split():
    assert split_query("오후 작업으로 맨홀 도장, 환기 안 됨")[1:] == ["오후 작업으로 맨홀 도장", "환기 안 됨"]
    assert split_query("벌목 작업 후 굴착기로 정리")[1:] == ["벌목 작업", "굴착기로 정리"]


def test_keyword_search_without_match_is_empty(searcher):
    assert len(searcher.search("오늘 점심 메뉴 추천해줘", mode="bm25")) == 0


@pytest.mark.parametrize("query", ["오늘 점심 메뉴 추천해줘", "안녕하세요", "주식 투자 방법 알려줘", "아이폰 배터리 교체"])
def test_unrelated_question_has_no_evidence(searcher, query):
    assert len(searcher.search_chat(query)) == 0


@pytest.mark.parametrize("query", ["맨홀", "발파", "감전", "케이슨 거치", "TBM 굴진", "가로수 이식", MANHOLE])
def test_short_or_rare_work_is_not_rejected(searcher, query):
    assert len(searcher.search_chat(query)) == 10


def test_new_work_ignores_previous_work(searcher):
    assert ids(searcher.search_chat(MANHOLE, [GIRDER])) == ids(searcher.search(MANHOLE))


def test_short_new_work_is_included(searcher):
    found = ids(searcher.search_chat("맨홀", [GIRDER]))
    assert len(found) == len(set(found)) == 10
    assert set(ids(searcher.search("맨홀", 5))) <= set(found)


def test_follow_up_keeps_previous_work(searcher):
    docs = searcher.search_chat("옆에 학교가 있으면?", [GIRDER])
    assert docs["text"].str.contains("거더").sum() >= 5


def test_second_follow_up_still_finds_the_work(searcher):
    docs = searcher.search_chat("옆에 학교가 있으면?", [GIRDER, "그럼 비가 오면?"])
    assert docs["text"].str.contains("거더").sum() >= 5


def test_expanded_search_takes_turns_without_duplicates(searcher):
    base = searcher.search(GIRDER, 10)
    docs = searcher.expand(base, ["밀폐공간 질식", "전선 감전"], 10)
    assert len(docs) == docs["id"].nunique() == 10
    assert docs["id"].iloc[0] == base["id"].iloc[0]  # 입력 문장의 결과가 먼저 온다
    assert "질식" in set(docs["인적피해"]) and "감전" in set(docs["인적피해"])


def test_expansion_without_queries_keeps_base(searcher):
    base = searcher.search(GIRDER, 10)
    assert ids(searcher.expand(base, [], 10)) == ids(base)


def test_context_starts_from_the_latest_work(searcher):
    school, rain = "옆에 학교가 있으면?", "그럼 비가 오면?"
    assert searcher.context(school, [GIRDER, MANHOLE]) == [MANHOLE]
    assert searcher.context(school, [GIRDER, MANHOLE, rain]) == [MANHOLE, rain]
    assert searcher.context(MANHOLE, [GIRDER]) == []
    assert searcher.context(school, []) == []

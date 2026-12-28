import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from dfs_rag.data import ROOT

load_dotenv(ROOT / ".env")  # generate.py가 모델 설정을 읽기 전에 불러온다

from dfs_rag import ui
from dfs_rag.generate import backend, damage, from_evidence, hazard_queries, with_llm
from dfs_rag.search import Searcher

EXAMPLES = ["지하 10m 굴착, 흙막이 가시설 설치, 바로 옆에 차량이 다니는 도로가 있음",
            "교량 거더를 크레인으로 들어 올려 교각 위에 거치",
            "하수관로 매설을 위해 도로를 2m 깊이로 터파기",
            "맨홀 안에 들어가서 방수 도장 작업"]
CONNECTION = {"api": "Anthropic API 연결됨", "claude_code": "Claude 연결됨", None: "AI 없이 검색만 사용 중"}

st.set_page_config(page_title="DFS 위험요소 검토", page_icon=":material/engineering:", layout="centered")
st.html(ui.STYLE)


@st.cache_resource(show_spinner="검토 자료를 불러오고 있습니다")
def get_searcher():
    return Searcher()


def answer(query, k, use_llm, history):
    with st.status("관련 자료를 찾고 있습니다", expanded=False) as status:
        searcher, searched, failed = get_searcher(), [], ""
        history = searcher.context(query, history) if use_llm else []
        docs = searcher.search_chat(query, history, k)
        if use_llm and len(docs):
            status.update(label="이 작업에서 생길 수 있는 위험을 떠올리고 있습니다")
            try:
                searched = hazard_queries(query, history)
                docs = searcher.expand(docs, searched, k)
            except Exception as e:
                failed = f"AI가 위험을 떠올리지 못해 입력하신 문장으로만 찾았습니다. ({e})"
        result = {"searched": searched, "warning": failed, "items": from_evidence(docs), "evidence": {
            r["id"]: {"id": r["id"], "공종": r["공종"], "대상": r["객체"], "작업": r["작업"], "원인": r["원인"],
                      "피해": damage(r), "위험도": r["위험도"], "보고 건수": r["건수"],
                      "설계 대책": r["설계대책"], "시공 대책": r["시공대책"]} for r in docs.to_dict("records")}}
        if use_llm and len(docs):
            status.update(label=f"자료 {len(docs)}건을 검토해 정리하고 있습니다. 20초 정도 더 걸립니다")
            try:
                result.update(with_llm(query, docs, history))
            except Exception as e:
                result["warning"] = f"AI 정리에 실패해 검색된 자료를 그대로 보여드립니다. ({e})"
    return result


def to_csv(items) -> bytes:
    table = pd.DataFrame(items)
    table["근거"] = table["근거"].map(", ".join)
    return table.to_csv(index=False).encode("utf-8-sig")  # 엑셀에서 한글이 깨지지 않게 한다


def show(turn, index):
    result = turn["result"]
    st.html(ui.question(turn["query"]))
    if result.get("warning"):
        st.warning(result["warning"])
    if result["items"]:
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.html(ui.summary(result["items"]))
        right.download_button("표로 받기", to_csv(result["items"]), f"DFS_위험요소_{index + 1}.csv", "text/csv",
                              icon=":material/download:", key=f"csv{index}", width="stretch",
                              help="엑셀에서 열 수 있는 CSV 파일입니다.")
        st.html("".join(ui.card(item, result["evidence"]) for item in result["items"]))
    else:
        st.info("근거가 있는 위험요소를 찾지 못했습니다. 작업 종류, 장비, 주변 여건을 더 적어 주세요.")
    note = ui.note_text(result.get("note", ""))
    if note:
        with st.container(border=True):
            st.markdown("**추가 검토가 필요한 점**")
            st.markdown(note)
    if result.get("searched"):
        st.caption("함께 찾아본 위험: " + ", ".join(result["searched"]))
    if result.get("dropped"):
        st.caption(f"근거를 확인할 수 없는 항목 {result['dropped']}건은 제외했습니다.")


turns = st.session_state.setdefault("turns", [])
ai = backend()

with st.sidebar:
    st.html('<div class="brand">DFS 위험요소 검토<small>토목 설계안전성검토 도우미</small></div>')
    if st.button("새 검토 시작", icon=":material/add:", width="stretch", type="primary"):
        st.session_state.turns = []
        st.rerun()
    if turns:
        st.caption("이번 대화")
        for turn in turns:
            text = turn["query"]
            st.text(text if len(text) <= 26 else text[:26] + "…")
    with st.expander("검색 설정"):
        k = st.slider("검토할 자료 수", 5, 40, 30 if ai else 10, help="많을수록 폭넓게 찾지만 답변이 느려집니다.")
        use_llm = st.toggle("AI로 정리", value=bool(ai), disabled=not ai,
                            help="끄면 검색된 자료를 정리하지 않고 바로 보여줍니다.")
    st.html(ui.connection(CONNECTION.get(ai, "AI 연결됨"), bool(ai)))
    st.caption("자료: 국토안전관리원 위험요소 프로파일  \n결과는 검토용 초안이며 전문가 확인이 필요합니다.")

query = st.chat_input("작업 내용, 장비, 주변 여건을 적어 주세요")
welcome = st.empty()
if not turns and not query:
    with welcome.container():
        st.html(ui.HERO)
        for row in (EXAMPLES[:2], EXAMPLES[2:]):
            for col, example in zip(st.columns(2), row):
                if col.button(example, width="stretch"):
                    query = example
    if query:
        welcome.empty()

for i, turn in enumerate(turns):
    show(turn, i)
if query:
    st.html(ui.question(query))
    turns.append({"query": query, "result": answer(query, k, use_llm, [t["query"] for t in turns])})
    st.rerun()

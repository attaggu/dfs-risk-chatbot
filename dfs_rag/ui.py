"""화면 조각. 자료와 AI가 만든 글자는 모두 escape한 뒤 HTML에 넣는다."""
import re
from html import escape

STYLE = """<style>
.stMainBlockContainer{max-width:880px;padding-top:3rem;padding-bottom:8rem}
[data-testid="stBottomBlockContainer"]{max-width:880px;padding-left:1rem;padding-right:1rem}[data-testid="stChatInput"]{max-width:none;width:100%}[data-testid="stChatInput"]>div{border:1px solid #b9c8ce}
.stMain, .stSidebar, .stSidebar p, .stMain p, .stMain button p{word-break:keep-all}
.brand{font-size:1.15rem;font-weight:700;letter-spacing:-.02em;line-height:1.35}
.brand small{display:block;font-size:.8rem;font-weight:400;color:#5a6872;letter-spacing:0;margin-top:2px}
.conn{font-size:.82rem;color:#46545e;display:flex;align-items:center;gap:7px}
.conn i{width:8px;height:8px;border-radius:50%;background:#2c9a6a;flex:none}.conn.off i{background:#a3adb4}
.hero{padding:9vh 0 1.2rem}
.hero h1{font-size:2.1rem;line-height:1.35;letter-spacing:-.03em;font-weight:700;margin:0;padding:0}
.hero p{color:#46545e;font-size:1.03rem;line-height:1.65;margin:.9rem 0 0;max-width:36em}
.ask{display:flex;justify-content:flex-end;margin:1.2rem 0 .6rem}
.ask div{background:#0f3f4b;color:#fff;border-radius:16px 16px 4px 16px;padding:.75rem 1.1rem;max-width:80%;line-height:1.55;white-space:pre-wrap;overflow-wrap:anywhere}
.sum{font-size:1.12rem;font-weight:700;letter-spacing:-.02em;margin:.4rem 0 .1rem}
.sum span{font-weight:400;font-size:.9rem;color:#5a6872;letter-spacing:0;margin-left:.5rem}
.risk{border:1px solid #dbe3e6;border-radius:12px;padding:1.15rem 1.3rem 1rem;margin-top:.8rem;background:#fff;overflow-wrap:anywhere}
.risk header{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem}
.risk .work{font-size:.85rem;color:#5a6872}
.risk h3{font-size:1.1rem;line-height:1.45;letter-spacing:-.015em;margin:.1rem 0 0;padding:0;font-weight:700}
.risk .dmg{font-size:.93rem;margin-top:.35rem;color:#33414b}
.lv{flex:none;font-size:.82rem;font-weight:600;border-radius:6px;padding:.22rem .6rem;white-space:nowrap}
.lv.high{background:#fbe5dc;color:#9c3510}.lv.mid{background:#fbf0cf;color:#775400}.lv.low{background:#e2f0e9;color:#1d6646}
.act{display:grid;grid-template-columns:1fr 1fr;gap:1.4rem;margin-top:.95rem;padding-top:.9rem;border-top:1px solid #e8edef}
.act b{display:block;font-size:.85rem;color:#0f5f6e;margin-bottom:.2rem}.act p{margin:0;font-size:.94rem;line-height:1.6}
.risk details{margin-top:.85rem;font-size:.88rem;color:#46545e}
.risk summary{cursor:pointer;color:#0f5f6e;width:fit-content}.risk summary:focus-visible{outline:2px solid #0f5f6e;outline-offset:3px;border-radius:3px}
.src{padding:.65rem 0;border-top:1px solid #e8edef;line-height:1.6}.src:first-of-type{margin-top:.6rem}.src strong{color:#1b2630}
.stButton button{text-align:left;justify-content:flex-start;line-height:1.5}
@media(max-width:640px){.act{grid-template-columns:1fr;gap:.8rem}.hero{padding-top:3vh}.hero h1{font-size:1.6rem}.ask div{max-width:92%}}
</style>"""

HERO = """<div class="hero"><h1>어떤 작업을 검토할까요?</h1>
<p>작업 내용과 주변 여건을 적으면 실제 설계안전성검토 자료에서 위험요소와 예상 피해, 대책을 찾아 근거와 함께 정리합니다.</p></div>"""


def risk_level(score):
    """위험도(가능성 × 심각성)를 세 단계로 나눈다. 값이 없으면 None."""
    if score is None or score != score:
        return None
    return ("high", "높음") if score >= 12 else ("mid", "보통") if score >= 6 else ("low", "낮음")


def item_score(item, evidence):
    scores = [evidence[i]["위험도"] for i in item["근거"] if i in evidence and evidence[i]["위험도"] == evidence[i]["위험도"]]
    return max(scores, default=None)


def question(text) -> str:
    return f'<div class="ask"><div>{escape(text)}</div></div>'


def connection(label, on) -> str:
    return f'<div class="conn{"" if on else " off"}"><i></i>{escape(label)}</div>'


def summary(items) -> str:
    used = len({i for item in items for i in item["근거"]})
    return f'<div class="sum">위험요소 {len(items)}건<span>근거 자료 {used}건</span></div>'


def source(e) -> str:
    lines = [f'<strong>{escape(e["id"])}</strong> {escape(e["공종"])} · {escape(e["대상"])} · {escape(e["작업"])}',
             f'원인: {escape(e["원인"])} → {escape(e["피해"])}']
    for name in ("설계 대책", "시공 대책"):
        if e[name]:
            lines.append(f"{name}: {escape(' / '.join(e[name]))}")
    lines.append(f'같은 위험 보고 {e["보고 건수"]}건')
    return f'<div class="src">{"<br>".join(lines)}</div>'


def card(item, evidence) -> str:
    score = item_score(item, evidence)
    level = risk_level(score)
    chip = (f'<span class="lv {level[0]}" title="근거 자료의 가능성 × 심각성 중 가장 높은 값">'
            f'위험도 {level[1]} {score:g}</span>') if level else ""
    sources = [source(evidence[i]) for i in item["근거"] if i in evidence]
    return f"""<article class="risk"><header><div><div class="work">{escape(item["작업"])}</div>
<h3>{escape(item["위험요소"])}</h3></div>{chip}</header><div class="dmg">예상 피해: {escape(item["예상 피해"])}</div>
<div class="act"><div><b>설계 대책</b><p>{escape(item["설계 대책"])}</p></div>
<div><b>시공 대책</b><p>{escape(item["시공 대책"])}</p></div></div>
<details><summary>근거 {len(sources)}건 보기</summary>{"".join(sources)}</details></article>"""


def note_text(note) -> str:
    """AI가 앞에 붙인 '추가 검토 필요' 제목은 화면 제목과 겹치므로 뺀다."""
    return re.sub(r"^\s*[\[*#]*\s*추가 검토 필요\s*[\]*]*\s*(\([^)\n]*\))?\s*[:：]?\s*", "", note).strip()

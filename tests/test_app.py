import json

from streamlit.testing.v1 import AppTest

from dfs_rag import ui
from dfs_rag.data import ROOT

ITEM = {"작업": "굴착", "위험요소": "<script>x</script>", "예상 피해": "붕괴", "설계 대책": "a", "시공 대책": "b", "근거": ["R1"]}
EVIDENCE = {"R1": {"id": "R1", "공종": "토공사", "대상": "지반", "작업": "굴착", "원인": "침하", "피해": "붕괴",
                   "위험도": 12.0, "보고 건수": 2, "설계 대책": [], "시공 대책": ["계측"]}}


def test_chat_keeps_history_and_resets(monkeypatch):
    monkeypatch.setenv("DFS_BACKEND", "none")  # 테스트에서 실제 AI를 부르지 않는다
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception
    next(b for b in app.button if b.label.startswith("교량 거더")).click().run()
    assert not app.exception and len(app.session_state.turns) == 1
    app.chat_input[0].set_value("맨홀 안에서 방수 도장 작업").run()
    assert not app.exception and len(app.session_state.turns) == 2
    assert all(t["result"]["items"] for t in app.session_state.turns)
    next(b for b in app.button if b.label == "새 검토 시작").click().run()
    assert not app.exception and app.session_state.turns == []


def test_card_escapes_text_and_shows_level():
    html = ui.card(ITEM, EVIDENCE)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "위험도 높음 12" in html and "계측" in html


def test_missing_score_has_no_level():
    evidence = {"R1": {**EVIDENCE["R1"], "위험도": float("nan")}}
    assert 'class="lv' not in ui.card(ITEM, evidence)


def test_note_heading_is_removed():
    assert ui.note_text("[추가 검토 필요] 지하수위") == "지하수위"
    assert ui.note_text("추가 검토 필요: 지하수위") == "지하수위"
    assert ui.note_text("추가 검토 필요(근거에 없는 사항):\n1) 지하수위") == "1) 지하수위"
    assert ui.note_text("") == ""


def run_with_fake_ai(tmp_path, monkeypatch, output, query):
    calls = tmp_path / "calls"
    script = tmp_path / "claude"
    script.write_text(f"#!/bin/sh\ncat > /dev/null\necho x >> {calls}\ncat <<'EOF'\n{json.dumps(output)}\nEOF\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("DFS_BACKEND", "claude_code")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.chat_input[0].set_value(query).run()
    assert not app.exception
    return app.session_state.turns[-1]["result"], len(calls.read_text().split()) if calls.exists() else 0


def test_ai_queries_widen_the_evidence(tmp_path, monkeypatch):
    output = {"is_error": False, "structured_output": {"queries": ["전선 감전"], "items": [], "note": ""}}
    result, calls = run_with_fake_ai(tmp_path, monkeypatch, output, "맨홀 안에서 방수 도장 작업")
    assert calls == 2 and result["searched"] == ["전선 감전"]
    assert any("감전" in e["피해"] for e in result["evidence"].values())


def test_failed_ai_still_shows_evidence(tmp_path, monkeypatch):
    result, _ = run_with_fake_ai(tmp_path, monkeypatch, {"is_error": True, "result": "limit"}, "맨홀 안에서 방수 도장 작업")
    assert result["items"] and "limit" in result["warning"]


def test_unrelated_question_does_not_call_ai(tmp_path, monkeypatch):
    result, calls = run_with_fake_ai(tmp_path, monkeypatch, {"is_error": True}, "오늘 점심 메뉴 추천해줘")
    assert calls == 0 and result["items"] == []


def test_follow_up_sends_only_the_latest_work_to_ai(tmp_path, monkeypatch):
    sent = tmp_path / "sent"
    output = {"is_error": False, "structured_output": {"queries": ["맨홀 질식"], "items": [], "note": ""}}
    script = tmp_path / "claude"
    script.write_text(f"#!/bin/sh\ncat > {sent}.$$\ncat <<'EOF'\n{json.dumps(output)}\nEOF\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("DFS_BACKEND", "claude_code")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    for query in ("교량 거더를 크레인으로 들어 올려 교각 위에 거치", "맨홀 안에서 방수 도장 작업", "옆에 학교가 있으면?"):
        app.chat_input[0].set_value(query).run()
    last = [p.read_text() for p in tmp_path.glob("sent.*") if "옆에 학교가" in p.read_text()]
    assert len(last) == 2
    assert all("맨홀 안에서" in text and "교량 거더를 크레인으로" not in text for text in last)

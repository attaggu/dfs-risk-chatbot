"""실제 API 대신 로컬 가짜 서버로 요청 형식과 응답 처리를 확인한다."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dfs_rag.data import load_documents
from dfs_rag.generate import MAX_QUERIES, backend, hazard_queries, with_llm


@pytest.fixture
def server(monkeypatch):
    state = {"stop": "end_turn"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["request"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            item = dict(work="굴착", hazard="붕괴", damage="매몰", design_measure="a", construction_measure="b")
            text = json.dumps({"note": "추가 검토 필요", "items": [
                {**item, "evidence": ["R00000", "R99999"]}, {**item, "evidence": ["R88888"]}]})
            body = json.dumps({"id": "m", "type": "message", "role": "assistant", "model": "x",
                               "content": [{"type": "text", "text": text}], "stop_reason": state["stop"],
                               "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{http.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("DFS_BACKEND", "api")
    yield state
    http.shutdown()


def test_llm_answer_is_verified(server):
    result = with_llm("굴착", load_documents().head(5), ["이전 작업"])
    assert [i["근거"] for i in result["items"]] == [["R00000"]]
    assert result["dropped"] == 1 and result["note"] == "추가 검토 필요"
    assert server["request"]["output_config"]["format"]["type"] == "json_schema"
    assert "NaN" not in server["request"]["messages"][0]["content"]


def test_incomplete_answer_is_rejected(server):
    server["stop"] = "max_tokens"
    with pytest.raises(RuntimeError):
        with_llm("굴착", load_documents().head(5))


def fake_claude(tmp_path, monkeypatch, output):
    script = tmp_path / "claude"
    script.write_text(f"#!/bin/sh\ncat > /dev/null\ncat <<'EOF'\n{json.dumps(output)}\nEOF\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("DFS_BACKEND", raising=False)


def test_claude_code_is_used_without_key(tmp_path, monkeypatch):
    item = dict(work="굴착", hazard="붕괴", damage="매몰", design_measure="a", construction_measure="b")
    fake_claude(tmp_path, monkeypatch, {"is_error": False, "structured_output": {
        "note": "", "items": [{**item, "evidence": ["R00000"]}]}})
    assert backend() == "claude_code"
    assert with_llm("굴착", load_documents().head(5))["items"][0]["근거"] == ["R00000"]


def test_claude_code_error_is_reported(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch, {"is_error": True, "result": "limit"})
    with pytest.raises(RuntimeError, match="limit"):
        with_llm("굴착", load_documents().head(5))


def test_hazard_queries_are_cleaned(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch, {"is_error": False, "structured_output": {
        "queries": [" 맨홀 질식 ", "", "맨홀 질식", *[f"위험 {i}" for i in range(20)]]}})
    queries = hazard_queries("맨홀 작업", ["이전 작업"])
    assert queries[:2] == ["맨홀 질식", "위험 0"] and len(queries) == MAX_QUERIES

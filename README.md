# DFS 위험요소 도출 챗봇

토목 작업 내용을 글로 적으면 실제 설계안전성검토(DFS) 자료를 검색해 **위험요소 · 예상 피해 · 설계/시공 대책**을 근거와 함께 정리하는 RAG 챗봇입니다. 재직 중 개발했던 시스템의 자료가 남아 있지 않아 공개 데이터로 새로 개발했습니다.

앞선 프로젝트: [rag-safety-chatbot](https://github.com/attaggu/rag-safety-chatbot)(사고사례 검색 RAG), [hazard-extraction-agent](https://github.com/attaggu/hazard-extraction-agent)(Tool Calling 에이전트)

## 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

AI 연결은 자동으로 정해집니다.

1. `.env`에 `ANTHROPIC_API_KEY`가 있으면 API를 씁니다 (`cp .env.example .env`).
2. 없으면 이 컴퓨터에 로그인된 Claude Code(`claude`)를 씁니다. **본인 컴퓨터에서 혼자 쓰는 용도**이며, 다른 사람에게 공개하는 배포에는 API 키를 쓰세요.
3. 둘 다 없으면 검색 근거를 그대로 표로 보여줍니다.

기본 모델은 `claude-opus-5-6`이며 `DFS_MODEL`로 바꿀 수 있습니다.

## 구조

```
[색인]  위험요소 CSV → 정제·묶기 → e5 임베딩 → Chroma 벡터 DB
[질문]  작업 내용 → 작업별 구절 분할 → 구절마다 BM25 + Chroma 검색 → 순위 결합(RRF)
        → 다양성 재정렬(MMR) → LLM 표 정리 → 근거 id 검증 → 화면
```

- 데이터: 47,559건 중 토목 자료를 정제하고, 같은 위험을 묶어 문서 10,767개로 구성
- 임베딩: `intfloat/multilingual-e5-small` (384차원, 로컬 실행)
- 벡터 DB: Chroma (`data/chroma`, 코사인 거리). 데이터나 모델이 바뀌면 옛 색인을 감지해 다시 만들라고 알림
- LLM이 적은 근거 id를 코드로 대조해, 검색되지 않은 근거만 가진 항목은 제외

## 검색 성능

위험 재현율@10 = 정답 위험요소 중 상위 10건 안에서 찾은 비율

| 검색 방식 | 개발용 15문제 | 확인용 8문제 |
|---|---|---|
| 키워드(BM25) | 53.9% | 58.3% |
| 의미 검색, 이전 모델(MiniLM) | 23.9% | 25.0% |
| 의미 검색, 현재 모델(e5 + Chroma) | 51.1% | 58.3% |
| 결합(RRF) | 48.3% | 62.5% |
| 결합 + 다양성 재정렬 | 56.1% | 62.5% |
| 작업별 분할 키워드 + 다양성 재정렬 | **63.3%** | 58.3% |
| 작업별 분할 결합 + 다양성 재정렬 (현재 기본값) | 62.8% | **70.8%** |

- 임베딩 모델을 바꾸자 의미 검색 재현율이 두 배 이상 올랐습니다.
- 현재 방식은 두 문제 묶음에서 모두 BM25보다 재현율이 높지만, 관련 결과 비율은 낮습니다(개발용 80.0% → 70.0%, 확인용 68.8% → 56.2%).
- 문제가 23개뿐이라 몇 개 차이로 수치가 크게 바뀝니다. 자세한 결과는 [eval/results.md](eval/results.md)에 있습니다.

## 한계와 다음 단계

- 평가 정답은 AI가 만든 초안이며 **DFS 실무자 검수 전**입니다.
- 근거 검증은 id의 존재만 확인합니다. 답변 내용이 근거와 맞는지는 아직 평가하지 않습니다.
- 다음: 정답 검수와 문제 확대 → 더 큰 임베딩 모델 비교 → LLM 답변 평가 → 도면 인식
- 결과는 검토용 초안이며 전문가 확인을 대신하지 않습니다.

## 개발

```bash
python -m pytest tests          # 테스트
python -m dfs_rag.evaluate      # 성능 평가
python -m dfs_rag.build         # 데이터가 바뀌면 색인 다시 만들기 (몇 분 걸림)
```

설계 이유는 [docs/design.md](docs/design.md)에 있습니다.

데이터 출처: [국토안전관리원_위험요소프로파일](https://www.data.go.kr/data/15090644/fileData.do) (공공데이터포털, 이용허락범위 제한 없음)

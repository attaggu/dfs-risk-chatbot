"""문서를 임베딩해 Chroma 벡터 DB(data/chroma)에 넣는다."""
from .data import load_documents
from .store import DB_PATH, Embedder, connect, save

if __name__ == "__main__":
    docs = load_documents()
    print(f"문서 {len(docs):,}개 임베딩 중", flush=True)
    vectors = Embedder().documents(docs["text"].tolist())
    print("저장:", DB_PATH, save(connect(), docs, vectors).count(), "개")

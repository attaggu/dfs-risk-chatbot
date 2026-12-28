"""임베딩 모델과 Chroma 벡터 DB."""
import hashlib

import numpy as np

from .data import ROOT

MODEL = "intfloat/multilingual-e5-small"
DB_PATH = ROOT / "data" / "chroma"
COLLECTION = "dfs_risks"
META = ["공종", "객체", "작업", "물적피해", "인적피해", "원인", "건수"]
BATCH = 1000


class Embedder:
    """e5 모델은 문서와 질문 앞에 서로 다른 머리말을 붙여야 제 성능이 나온다."""

    def __init__(self):
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        if MODEL not in {m["model"] for m in TextEmbedding.list_supported_models()}:
            TextEmbedding.add_custom_model(
                model=MODEL, pooling=PoolingType.MEAN, normalization=True,
                sources=ModelSource(hf=MODEL), dim=384, model_file="onnx/model.onnx", size_in_gb=0.47)
        self.model = TextEmbedding(MODEL, cache_dir=str(ROOT / ".cache" / "models"))

    def documents(self, texts) -> np.ndarray:
        # 길이가 비슷한 문장끼리 처리하면 채움(padding)이 줄어 빠르다
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = list(self.model.embed([f"passage: {texts[i]}" for i in order], batch_size=32))
        out = np.empty((len(texts), len(vectors[0])), dtype=np.float32)
        out[order] = vectors
        return out

    def query(self, text) -> np.ndarray:
        return next(iter(self.model.embed([f"query: {text}"])))


def fingerprint(docs) -> str:
    """데이터나 모델이 바뀌었는데 예전 색인을 쓰는 일을 막는다."""
    joined = "\n".join([MODEL, *(docs["id"] + docs["text"])])
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def connect(path=DB_PATH):
    import chromadb
    return chromadb.PersistentClient(str(path), settings=chromadb.Settings(anonymized_telemetry=False))


def save(client, docs, vectors):
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION, embedding_function=None, metadata={"fingerprint": fingerprint(docs), "model": MODEL},
        configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 200}})
    metadatas = docs[META].to_dict("records")
    for i in range(0, len(docs), BATCH):
        part = slice(i, i + BATCH)
        collection.add(ids=docs["id"].tolist()[part], embeddings=vectors[part],
                       documents=docs["text"].tolist()[part], metadatas=metadatas[part])
    return collection


def load(client, docs):
    hint = "`python -m dfs_rag.build`를 실행하세요."
    if COLLECTION not in [c.name for c in client.list_collections()]:
        raise FileNotFoundError(f"벡터 DB가 없습니다. {hint}")
    collection = client.get_collection(COLLECTION, embedding_function=None)
    if (collection.metadata or {}).get("fingerprint") != fingerprint(docs) or collection.count() != len(docs):
        raise ValueError(f"벡터 DB가 현재 데이터와 맞지 않습니다. {hint}")
    return collection

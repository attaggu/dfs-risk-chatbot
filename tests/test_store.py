import numpy as np
import pytest

from dfs_rag.data import load_documents
from dfs_rag.store import connect, load, save


def test_save_search_and_detect_stale_index(tmp_path):
    docs = load_documents().head(5)
    client = connect(tmp_path)
    with pytest.raises(FileNotFoundError):
        load(client, docs)
    save(client, docs, np.eye(5, dtype=np.float32))
    collection = save(client, docs, np.eye(5, dtype=np.float32))  # 다시 만들어도 중복되지 않는다
    assert collection.count() == 5
    found = load(client, docs).query(query_embeddings=[np.eye(5, dtype=np.float32)[3]], n_results=1)
    assert found["ids"][0] == [docs["id"].iloc[3]]
    with pytest.raises(ValueError):
        load(client, load_documents().head(4))

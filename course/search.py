"""ベクトル検索(講02)。キーワード検索・rerank は講07で足す。"""
import numpy as np

from . import llm


def _norm(m):
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


class Embedder:
    def __init__(self, model="text-embedding-3-small"):
        self.model = model

    def docs(self, texts, tag=""):
        return _norm(np.array(llm.embed(texts, model=self.model, tag=tag), dtype=np.float32))

    def query(self, text, tag=""):
        return _norm(np.array(llm.embed([text], model=self.model, tag=tag), dtype=np.float32))[0]


class VectorIndex:
    """全件のコサイン類似度で並べる(件数が数万までならこれで足りる)。"""

    def __init__(self, chunks, embedder, tag=""):
        self.chunks = chunks
        self.ids = [c["id"] for c in chunks]
        self.emb = embedder
        self.mat = embedder.docs([c["text"] for c in chunks], tag=tag)

    def search(self, query, k=5, tag=""):
        q = self.emb.query(query, tag=tag)
        s = self.mat @ q
        top = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in top]

    def by_id(self, chunk_id):
        return self.chunks[self.ids.index(chunk_id)]

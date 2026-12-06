"""検索: ベクトル検索(講02)、埋め込みモデルの切替(講06)、BM25・RRF・rerank(講07)。"""
import math
import threading
from collections import Counter

import numpy as np

from . import llm


def _norm(m):
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


class Embedder:
    """API(OpenAI)とローカル(sentence-transformers)を同じ形で呼ぶ(講06)。

    ローカルモデルを使うには `pip install sentence-transformers` と、動く huggingface-hub の版が要る
    (新しい huggingface-hub だと読めないことがある。README の環境構築を参照)。
    """

    LOCAL = {"ruri-v3-310m": ("cl-nagoya/ruri-v3-310m", "検索クエリ: ", "検索文書: "),
             "ruri-v3-130m": ("cl-nagoya/ruri-v3-130m", "検索クエリ: ", "検索文書: ")}

    def __init__(self, model="text-embedding-3-small"):
        self.model = model
        self._local_model = None

    def _local(self):
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer
            self._local_model = SentenceTransformer(self.LOCAL[self.model][0], device="cpu")
        return self._local_model

    def docs(self, texts, tag=""):
        if self.model in self.LOCAL:
            return self._local().encode([self.LOCAL[self.model][2] + t for t in texts], batch_size=16,
                                        normalize_embeddings=True, show_progress_bar=True)
        return _norm(np.array(llm.embed(texts, model=self.model, tag=tag), dtype=np.float32))

    def query(self, text, tag=""):
        if self.model in self.LOCAL:
            return self._local().encode([self.LOCAL[self.model][1] + text], normalize_embeddings=True)[0]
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


# ---- キーワード検索 (BM25、講07) ----

_tagger = None
_tagger_lock = threading.Lock()


def tokenize(text):
    """日本語は分かち書きしてから BM25 にかける。助詞・記号は捨てる。

    fugashi の Tagger はスレッドをまたいで同時に呼ぶと結果が壊れるので、鍵をかける
    (計測中に検索の値が回ごとにぶれる原因になった)。
    """
    global _tagger
    with _tagger_lock:
        if _tagger is None:
            import fugashi
            _tagger = fugashi.Tagger()
        out = []
        for w in _tagger(text):
            pos = w.feature.pos1 if hasattr(w.feature, "pos1") else ""
            if pos in ("助詞", "助動詞", "補助記号", "空白"):
                continue
            out.append(w.surface.lower())
    return out


class BM25Index:
    def __init__(self, chunks, k1=1.2, b=0.75):
        self.ids = [c["id"] for c in chunks]
        self.docs = [tokenize(c["text"]) for c in chunks]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query, k=10):
        q = tokenize(query)
        scores = np.zeros(len(self.ids))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            scores[i] = s
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]


def rrf(*rankings, k=60, top=10):
    """複数の順位リストを Reciprocal Rank Fusion で混ぜる(講07)。"""
    s = Counter()
    for r in rankings:
        for rank, (cid, _) in enumerate(r):
            s[cid] += 1 / (k + rank + 1)
    return s.most_common(top)


# ---- rerank (講07) ----

class Reranker:
    """query・チャンク本文を直接見て選び直す(CPU で1組約1秒)。

    `pip install sentence-transformers` と、動く huggingface-hub の版が要る。
    """

    def __init__(self, name="BAAI/bge-reranker-v2-m3", cache_path=None):
        self.name = name
        self._m = None
        from pathlib import Path
        self.cache_path = cache_path or Path(__file__).resolve().parent.parent / "cache" / f"rerank-{name.replace('/', '_')}.pkl"
        self.cache = {}
        if self.cache_path.exists():
            import pickle
            self.cache = pickle.load(open(self.cache_path, "rb"))

    def rerank(self, query, cands, texts, top=10):
        """cands = [(id, score)]、texts = {id: 本文}。"""
        need = [c for c, _ in cands if (query, c) not in self.cache]
        if need:
            if self._m is None:
                from sentence_transformers import CrossEncoder
                self._m = CrossEncoder(self.name, device="cpu", max_length=512)
            scores = self._m.predict([(query, texts[c]) for c in need], batch_size=8)
            for c, s in zip(need, scores):
                self.cache[(query, c)] = float(s)
        ranked = sorted(((c, self.cache[(query, c)]) for c, _ in cands), key=lambda x: -x[1])
        return ranked[:top]

    def save(self):
        import pickle
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(self.cache, open(self.cache_path, "wb"))

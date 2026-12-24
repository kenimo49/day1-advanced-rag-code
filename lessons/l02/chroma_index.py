"""同じ索引をベクトルDB(Chroma)に入れて検索する(講02)。

build_index.py は numpy で全件の近さを計算している(数万件まではこれで足りる)。
件数が増えたり、索引をファイルに残して別のプログラムから引いたりするなら、ベクトルDBに入れる。
中身は同じ埋め込みなので、上位の並びは numpy 版と同じになる。

使い方:
  pip install chromadb
  python3 lessons/l02/build_index.py      (先に numpy 版の索引を作っておく)
  python3 lessons/l02/chroma_index.py "質問文"
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402

INDEX_PATH = ROOT / "cache" / "l02_index.pkl"
CHROMA_DIR = ROOT / "cache" / "chroma"
DEFAULT_Q = "社員証忘れちゃいました。どこに言えばいいですか?"


def build(index):
    """numpy 版の索引の埋め込みを、そのまま Chroma に入れる(埋め込みの API をもう一度呼ばない)。"""
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = db.get_or_create_collection("l02", metadata={"hnsw:space": "cosine"})
    if col.count() != len(index.chunks):
        col.upsert(ids=index.ids, embeddings=index.mat.tolist(),
                   documents=[c["text"] for c in index.chunks],
                   metadatas=[{"doc": c["doc"]} for c in index.chunks])
    return col


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_Q
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    col = build(index)
    q = index.emb.query(question, tag="l02-ask")
    res = col.query(query_embeddings=[q.tolist()], n_results=5)

    print(f"質問: {question}")
    print(f"Chroma に入っているチャンク: {col.count()}件")
    print("Chroma の上位5件(近さ = 1 - cosine 距離):")
    for cid, dist, meta in zip(res["ids"][0], res["distances"][0], res["metadatas"][0]):
        print(f"  {1 - dist:.3f} {cid} ({meta['doc']})")
    same = [cid for cid, _ in index.search(question, k=5, tag="l02-ask")] == res["ids"][0]
    print(f"numpy 版と並びが同じか: {same}")


if __name__ == "__main__":
    main()

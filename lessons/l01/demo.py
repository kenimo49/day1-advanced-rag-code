"""完成形のデモ(講01)。第2弾(ナレッジグラフ・GraphRAG)のコードはまだ無いので、
第1弾でできる最良の形(見出し800字 + large + hybrid(BM25+RRF) + 書き換え + rerank)で見せる。

講01の例: 「来月ロンドン出張なんですが、宿泊費っていくらまで出ますか?」
別表の額(2級 6,500円)と、附則の「当分の間、同表に定める額の8割」の両方が根拠に要る。

rerank には sentence-transformers が要る(README参照、別venv推奨)。

使い方: python3 lessons/l01/demo.py ["質問文"]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.chunk import struct
from course.loader import load_docs
from course.search import BM25Index, Embedder, Reranker, VectorIndex, rrf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "l08"))
from rewrite import rewrite2  # noqa: E402

LARGE = "text-embedding-3-large"
DEFAULT_Q = "来月ロンドン出張なんですが、宿泊費っていくらまで出ますか?"
DEFAULT_ASKER = "営業部の部長(職位区分2級)。本社勤務"
DEFAULT_AS_OF = "2025-11-15"


def build(scale="L"):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    chunks = [c for d in docs for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag="l01-demo-build")
    bm25 = BM25Index(chunks)
    return index, bm25


def ask(index, bm25, reranker, question, k=20, asker_profile=None, as_of=None):
    """検索(k=20の広めの候補→rerankで5件に絞る)は質問文のまま行い、質問者・基準日は
    回答の段でだけ渡す(講08: 検索文に混ぜると悪くなる、講22: 職位区分で金額が決まる質問に要る)。"""
    q = rewrite2(question)
    cands = [c for c, _ in rrf(index.search(q, k=k, tag="l01-demo-ask"), bm25.search(q, k=k), top=k)]
    texts = {c["id"]: c["text"] for c in index.chunks}
    top5 = [c for c, _ in reranker.rerank(question, [(c, 0) for c in cands], texts, top=5)]
    chunks = [index.by_id(cid) for cid in top5]
    out = answer(question, chunks, tag="l01-demo-answer", asker_profile=asker_profile, as_of=as_of)
    return out, chunks


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_Q
    print("索引を作成中(見本10本+規模Lの残り)...", file=sys.stderr)
    index, bm25 = build()
    reranker = Reranker()
    out, chunks = ask(index, bm25, reranker, question, asker_profile=DEFAULT_ASKER, as_of=DEFAULT_AS_OF)
    reranker.save()
    print(f"質問: {question}")
    print(f"回答: {out['answer']}")
    print("\n根拠にしたチャンク:")
    for cid in out["context_ids"]:
        c = next(x for x in chunks if x["id"] == cid)
        print(f"  [{c['doc']}] {c['text'][:80].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    main()

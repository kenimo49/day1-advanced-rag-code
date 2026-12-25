"""1問を、ベクトル・BM25・RRF・rerank・RRF+別名 の5通りの並びで見る(講07)。

根拠を含むチャンクに ★ を付けて、上位10件を並べる。BM25 の分かち書きも表示する。
キャッシュに無い呼び出しをすると費用がかかるので、講07 の hybrid.py・rerank.py を一度回してから使う。

使い方: python3 lessons/l07/show_question.py Q1033 [Q1024 ...] [--scale S|L] [--no-rerank] [--list]
  1行目に、根拠の入った順位を方法ごとに並べる(圏外=上位10件に無い)。--list で上位10件の中身も出す。
  「RRF+別名」は hybrid.py の別名の辞書で質問を広げてから RRF で混ぜたもの。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from course.chunk import struct
from course.loader import load_docs, load_questions
from course.score import norm
from course.search import BM25Index, Embedder, VectorIndex, rrf, tokenize
from hybrid import expand, load_alias

LARGE = "text-embedding-3-large"


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def head(text, n=34):
    line = " ".join(text.split())
    return line[:n] + ("…" if len(line) > n else "")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
    ids = [a for a in args if a.startswith("Q")]
    chunks = [c for d in docs_for(scale) for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag=f"l07-{scale}-build")
    bm25 = BM25Index(chunks)
    texts = {c["id"]: c["text"] for c in chunks}
    alias = load_alias()
    reranker = None
    if "--no-rerank" not in sys.argv:
        from course.search import Reranker
        reranker = Reranker()
    qs = {q["qa_id"]: q for q in load_questions(ROOT / "data" / "queries", split="test")}
    for qid in ids:
        qa = qs[qid]
        quotes = [norm(e["quote"]) for e in qa["evidence"]]
        mark = lambda cid: "★" if any(q in norm(texts[cid]) for q in quotes) else " "
        print(f"## {qid}({qa['qtype']}) {qa['question']}")
        print(f"   根拠: {', '.join(sorted({e['doc_id'] for e in qa['evidence']}))}")
        print(f"   BM25 の分かち書き: {' / '.join(tokenize(qa['question']))}")
        vec = index.search(qa["question"], k=10, tag=f"l07-{scale}-vector-ask")
        bm = bm25.search(qa["question"], k=10)
        hy = rrf(vec, bm, top=10)
        cols = {"ベクトル": [c for c, _ in vec], "BM25": [c for c, _ in bm], "RRF": [c for c, _ in hy]}
        if reranker:
            cols["rerank"] = [c for c, _ in reranker.rerank(qa["question"], [(c, 0) for c in cols["RRF"]], texts, top=10)]
        wide = expand(qa["question"], alias)
        cols["RRF+別名"] = [c for c, _ in rrf(index.search(wide, k=10, tag=f"l07-{scale}-alias-ask"), bm25.search(wide, k=10), top=10)]
        if wide != qa["question"]:
            print(f"   別名で広げた質問: {wide}")
        first = lambda ranked: next((f"{i + 1}位" for i, cid in enumerate(ranked) if mark(cid) == "★"), "圏外")
        print("   根拠の順位: " + " / ".join(f"{name} {first(r)}" for name, r in cols.items()))
        if "--list" not in sys.argv:
            print()
            continue
        for name, ranked in cols.items():
            print(f"   [{name}]")
            for i, cid in enumerate(ranked):
                print(f"    {i + 1:>2} {mark(cid)} {cid:<10} {head(texts[cid])}")
        print()
    if reranker and reranker.scored:
        reranker.save()


if __name__ == "__main__":
    main()

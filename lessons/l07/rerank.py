"""hybrid で拾った10件を、query・チャンク本文を見て選び直す(講07のrerank)。

`sentence-transformers` と、動く huggingface-hub の版(1系)が要る。通常の venv と衝突するときは
別の venv を用意する(README参照)。CPU で1組約1秒。

使い方: python3 lessons/l07/rerank.py [--scale S|L|both]
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import struct
from course.loader import load_docs, load_questions
from course.score import norm
from course.search import BM25Index, Embedder, Reranker, VectorIndex, rrf

LARGE = "text-embedding-3-large"


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def first_hit(evidence, chunk_texts_norm):
    quotes = [norm(e["quote"]) for e in evidence]
    for i, t in enumerate(chunk_texts_norm):
        if any(q in t for q in quotes):
            return i + 1
    return None


def measure(index, bm25, questions, reranker=None, k=10, tag="l07rr"):
    texts = {c["id"]: c["text"] for c in index.chunks}

    def rank(qa):
        cands = [c for c, _ in rrf(index.search(qa["question"], k=k, tag=f"{tag}-ask"), bm25.search(qa["question"], k=k), top=k)]
        if reranker:
            cands = [c for c, _ in reranker.rerank(qa["question"], [(c, 0) for c in cands], texts, top=k)]
        return [norm(texts[c]) for c in cands]

    with ThreadPoolExecutor(8 if reranker is None else 1) as ex:
        ranked = list(ex.map(rank, questions))
    firsts = [first_hit(qa["evidence"], t) for qa, t in zip(questions, ranked)]
    n = len(firsts)
    return {"hit1": sum(1 for f in firsts if f == 1) / n, "hit5": sum(1 for f in firsts if f and f <= 5) / n}


def candidates(scale, ks, sample):
    """何件拾って rerank にかけるか(講07)。候補の数を変えて、上位5件の当たりと rerank の時間を比べる。

    rerank は CPU で1組約1秒かかるので、候補を増やすと時間がそのまま伸びる。--sample で問を絞って測る。
    """
    reranker = Reranker()
    chunks = [c for d in docs_for(scale) for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag=f"l07rr-{scale}-build")
    bm25 = BM25Index(chunks)
    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                 if qa.get("evidence") and qa.get("qtype") != "unanswerable"][:sample]
    print(f"# 規模{scale}: 質問{len(questions)}件", file=sys.stderr)
    print("| 候補の数 | hybrid 上位5件 | +rerank 上位5件 | rerank にかけた組 | かかった時間(秒) |")
    for k in ks:
        before = measure(index, bm25, questions, reranker=None, k=k, tag=f"l07rr-{scale}-before")
        t0, n0 = time.time(), reranker.scored
        after = measure(index, bm25, questions, reranker=reranker, k=k, tag=f"l07rr-{scale}-after")
        print(f"| {k} | {before['hit5']:.3f} | {after['hit5']:.3f} | {len(questions) * k} "
              f"(新しく計算 {reranker.scored - n0}) | {time.time() - t0:.0f} |")
        reranker.save()


def main():
    if "--cands" in sys.argv:
        ks = [int(x) for x in sys.argv[sys.argv.index("--cands") + 1].split(",")]
        sample = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
        scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
        return candidates(scale, ks, sample)
    scale_arg = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "both"
    scales = ["S", "L"] if scale_arg == "both" else [scale_arg]
    reranker = Reranker()

    rows = {}
    for scale in scales:
        docs = docs_for(scale)
        chunks = [c for d in docs for c in struct(d, 800)]
        index = VectorIndex(chunks, Embedder(LARGE), tag=f"l07rr-{scale}-build")
        bm25 = BM25Index(chunks)
        questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                     if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
        print(f"# 規模{scale}: チャンク{len(chunks)}件、質問{len(questions)}件", file=sys.stderr)

        before = measure(index, bm25, questions, reranker=None, tag=f"l07rr-{scale}-before")
        print(f"  hybrid: hit1={before['hit1']:.3f} hit5={before['hit5']:.3f}", file=sys.stderr)
        after = measure(index, bm25, questions, reranker=reranker, tag=f"l07rr-{scale}-after")
        print(f"  hybrid+rerank: hit1={after['hit1']:.3f} hit5={after['hit5']:.3f}", file=sys.stderr)
        reranker.save()
        rows[scale] = (before, after)

    print("| 方法 | " + " | ".join(f"{s} 上位1件 | {s} 上位5件" for s in scales) + " |")
    for name, idx in [("hybrid", 0), ("hybrid+rerank", 1)]:
        row = [name]
        for s in scales:
            r = rows[s][idx]
            row += [f"{r['hit1']:.3f}", f"{r['hit5']:.3f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()

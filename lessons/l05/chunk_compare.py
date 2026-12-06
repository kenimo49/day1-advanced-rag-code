"""チャンクの切り方を比べる(講05)。

固定長(300・500・800字)と見出し区切り(500・800・1200字)を、規模S・Lそれぞれで
ベクトル検索(small)の上位1件・上位5件の正解率で比べる。根拠のある問だけを使う。

使い方: python3 lessons/l05/chunk_compare.py [--scale S|L|both]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import fixed, struct
from course.loader import load_docs, load_questions
from course.score import norm
from course.search import Embedder, VectorIndex

CONFIGS = [("固定300字", fixed, 300), ("固定500字", fixed, 500), ("固定800字", fixed, 800),
          ("見出し500字", struct, 500), ("見出し800字", struct, 800), ("見出し1200字", struct, 1200)]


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


def measure(docs, fn, size, questions, k=10, tag="l05"):
    chunks = []
    for d in docs:
        chunks += fn(d, size)
    index = VectorIndex(chunks, Embedder(), tag=f"{tag}-build")

    def rank(qa):
        hits = index.search(qa["question"], k=k, tag=f"{tag}-ask")
        return [norm(index.by_id(cid)["text"]) for cid, _ in hits]

    with ThreadPoolExecutor(8) as ex:
        ranked = list(ex.map(rank, questions))
    firsts = [first_hit(qa["evidence"], texts) for qa, texts in zip(questions, ranked)]
    n = len(firsts)
    return {"chunks": len(chunks),
            "hit1": sum(1 for f in firsts if f == 1) / n,
            "hit5": sum(1 for f in firsts if f and f <= 5) / n}


def main():
    scale_arg = "both"
    if "--scale" in sys.argv:
        scale_arg = sys.argv[sys.argv.index("--scale") + 1]
    scales = ["S", "L"] if scale_arg == "both" else [scale_arg]

    print("| 切り方 | " + " | ".join(f"{s} チャンク数 | {s} 上位1件 | {s} 上位5件" for s in scales) + " |")
    print("|---|" + "---|" * (3 * len(scales)))
    results = {}
    for scale in scales:
        docs = docs_for(scale)
        questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                     if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
        print(f"# 規模{scale}: 文書{len(docs)}件、根拠のある質問{len(questions)}件", file=sys.stderr)
        for label, fn, size in CONFIGS:
            r = measure(docs, fn, size, questions, tag=f"l05-{scale}-{label}")
            results[(scale, label)] = r
            print(f"  {label}: chunks={r['chunks']} hit1={r['hit1']:.3f} hit5={r['hit5']:.3f}", file=sys.stderr)

    for label, _, _ in CONFIGS:
        row = [label]
        for scale in scales:
            r = results[(scale, label)]
            row += [str(r["chunks"]), f"{r['hit1']:.3f}", f"{r['hit5']:.3f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()

"""キーワード検索(BM25)と混ぜて選び直す(講07)。見出し800字+large で vector と hybrid(RRF)を比べる。
別名の辞書(精算くん=経費精算システム=EXなど、Fernlightのgraph/nodes)で質問を広げたものも比べる。

使い方: python3 lessons/l07/hybrid.py [--scale S|L|both]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import struct
from course.loader import load_docs, load_questions
from course.score import norm
from course.search import BM25Index, Embedder, VectorIndex, rrf

LARGE = "text-embedding-3-large"


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def load_alias(path=None):
    """Fernlight の graph/nodes から、System・Dept の別名の組を取り出す(講07)。"""
    import pyarrow.parquet as pq
    rows = pq.read_table(path or ROOT / "data" / "graph" / "nodes.parquet").to_pylist()
    out = []
    for r in rows:
        if r["kind"] in ("System", "Dept") and r["aliases"]:
            out.append([r["name"]] + [a for a in r["aliases"].split(";") if a])
    return out


def expand(q, alias):
    add = []
    for names in alias:
        if any(n in q for n in names):
            add += [n for n in names if n not in q and n not in add]
    return q + (" (" + " / ".join(add) + ")" if add else "")


def first_hit(evidence, chunk_texts_norm):
    quotes = [norm(e["quote"]) for e in evidence]
    for i, t in enumerate(chunk_texts_norm):
        if any(q in t for q in quotes):
            return i + 1
    return None


def measure(index, bm25, questions, mode, alias=None, k=10, tag="l07"):
    def rank(qa):
        q = expand(qa["question"], alias) if alias else qa["question"]
        rankings = []
        if mode in ("vector", "hybrid"):
            rankings.append(index.search(q, k=k, tag=f"{tag}-ask"))
        if mode in ("bm25", "hybrid"):
            rankings.append(bm25.search(q, k=k))
        ids = [c for c, _ in (rankings[0] if len(rankings) == 1 else rrf(*rankings, top=k))]
        return [norm(index.by_id(cid)["text"]) for cid in ids]

    with ThreadPoolExecutor(8) as ex:
        ranked = list(ex.map(rank, questions))
    firsts = [first_hit(qa["evidence"], texts) for qa, texts in zip(questions, ranked)]
    n = len(firsts)
    return {"hit1": sum(1 for f in firsts if f == 1) / n, "hit5": sum(1 for f in firsts if f and f <= 5) / n}


def main():
    scale_arg = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "both"
    scales = ["S", "L"] if scale_arg == "both" else [scale_arg]
    alias = load_alias()

    rows = {}
    for scale in scales:
        docs = docs_for(scale)
        chunks = []
        for d in docs:
            chunks += struct(d, 800)
        index = VectorIndex(chunks, Embedder(LARGE), tag=f"l07-{scale}-build")
        bm25 = BM25Index(chunks)
        questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                     if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
        print(f"# 規模{scale}: チャンク{len(chunks)}件、質問{len(questions)}件", file=sys.stderr)
        for mode, use_alias in [("vector", False), ("bm25", False), ("vector", True), ("hybrid", False), ("hybrid", True)]:
            name = mode + ("+alias" if use_alias else "")
            r = measure(index, bm25, questions, mode, alias if use_alias else None, tag=f"l07-{scale}-{name}")
            rows[(scale, name)] = r
            print(f"  {name}: hit1={r['hit1']:.3f} hit5={r['hit5']:.3f}", file=sys.stderr)

    print("| 方法 | " + " | ".join(f"{s} 上位5件" for s in scales) + " |")
    for name in ["vector", "bm25", "vector+alias", "hybrid", "hybrid+alias"]:
        row = [name] + [f"{rows[(s, name)]['hit5']:.3f}" for s in scales]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()

"""質問の型ごとに、ベクトル・BM25・RRF・rerank の上位5件の当たりを並べる(講07)。

rerank で根拠の順位が上がった問・下がった問の数と、別名の辞書で上位5件に入った問・外れた問の数も出す。
キャッシュに無い呼び出しをすると費用がかかるので、講07 の hybrid.py・rerank.py を一度回してから使う。

使い方: python3 lessons/l07/by_type.py [--scale S|L]
"""
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from course.chunk import struct
from course.loader import load_docs, load_questions
from course.score import norm
from course.search import BM25Index, Embedder, Reranker, VectorIndex, rrf
from hybrid import expand, load_alias

LARGE = "text-embedding-3-large"
TYPES = ["single", "multi_hop", "enumerate", "as_of"]


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def first_hit(quotes, ranked, texts):
    for i, cid in enumerate(ranked):
        if any(q in norm(texts[cid]) for q in quotes):
            return i + 1
    return None


def main():
    scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
    chunks = [c for d in docs_for(scale) for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag=f"l07-{scale}-build")
    bm25 = BM25Index(chunks)
    texts = {c["id"]: c["text"] for c in chunks}
    reranker = Reranker()
    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                 if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
    hits = defaultdict(lambda: defaultdict(int))
    count = defaultdict(int)
    moves = {"上がった": [], "下がった": [], "変わらない": 0}
    alias = load_alias()
    alias_in, alias_out, widened = [], [], 0
    for qa in questions:
        quotes = [norm(e["quote"]) for e in qa["evidence"]]
        vec = index.search(qa["question"], k=10, tag=f"l07-{scale}-vector-ask")
        bm = bm25.search(qa["question"], k=10)
        hy = [c for c, _ in rrf(vec, bm, top=10)]
        rr = [c for c, _ in reranker.rerank(qa["question"], [(c, 0) for c in hy], texts, top=10)]
        ranks = {"ベクトル": first_hit(quotes, [c for c, _ in vec], texts), "BM25": first_hit(quotes, [c for c, _ in bm], texts),
                 "RRF": first_hit(quotes, hy, texts), "rerank": first_hit(quotes, rr, texts)}
        count[qa["qtype"]] += 1
        for name, r in ranks.items():
            if r and r <= 5:
                hits[qa["qtype"]][name] += 1
        wide = expand(qa["question"], alias)
        if wide != qa["question"]:
            widened += 1
            al = first_hit(quotes, [c for c, _ in rrf(index.search(wide, k=10, tag=f"l07-{scale}-alias-ask"), bm25.search(wide, k=10), top=10)], texts)
            in5 = lambda r: bool(r and r <= 5)
            if in5(al) and not in5(ranks["RRF"]):
                alias_in.append(qa["qa_id"])
            if in5(ranks["RRF"]) and not in5(al):
                alias_out.append(qa["qa_id"])
        a, b = ranks["RRF"], ranks["rerank"]
        if a == b:
            moves["変わらない"] += 1
        elif a and b and b < a:
            moves["上がった"].append((qa["qa_id"], a, b))
        elif a and b:
            moves["下がった"].append((qa["qa_id"], a, b))
    if reranker.scored:
        reranker.save()
    names = ["ベクトル", "BM25", "RRF", "rerank"]
    print(f"# 規模{scale}: 質問{len(questions)}件(上位5件に根拠が入った割合)")
    print("| 型 | 問 | " + " | ".join(names) + " |")
    for t in TYPES:
        print(f"| {t} | {count[t]} | " + " | ".join(f"{hits[t][n] / count[t]:.3f}" for n in names) + " |")
    print(f"\n# rerank で根拠の順位が(上位10件の中で)上がった問 {len(moves['上がった'])}、"
          f"下がった問 {len(moves['下がった'])}、変わらない問 {moves['変わらない']}")
    print("下がった例: " + ", ".join(f"{q} {a}位→{b}位" for q, a, b in moves["下がった"][:8]))
    print("上がった例: " + ", ".join(f"{q} {a}位→{b}位" for q, a, b in moves["上がった"][:8]))
    print(f"\n# 別名の辞書で広がった問 {widened}。RRF と比べて上位5件に入った問 {len(alias_in)}、外れた問 {len(alias_out)}")
    print("入った: " + ", ".join(alias_in[:10]))
    print("外れた: " + ", ".join(alias_out[:10]))


if __name__ == "__main__":
    main()

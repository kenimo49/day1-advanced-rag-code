"""書き換えた検索文そのものと、根拠の順位を1問ずつ見る(講08)。

rewrite.py と同じ関数を呼ぶので、rewrite.py を一度回してあればキャッシュから返る(費用 0)。

使い方:
  python3 lessons/l08/show_rewrite.py Q1007 Q1022 [--scale S|L]   1問ずつ、各方法の検索文と根拠の順位
  python3 lessons/l08/show_rewrite.py --summary [--scale S|L]     上位5件に入った/外れた問の数、資料の種類名が足された数、型ごとの当たり、分解の個数
"""
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from course.chunk import struct
from course.loader import load_questions
from course.score import norm
from course.search import BM25Index, Embedder, VectorIndex, rrf
from rewrite import LARGE, decompose, docs_for, first_hit, hybrid_search, hyde, persona, rewrite, rewrite2

KINDS = ["規程", "マニュアル", "お知らせ", "社内ポータル", "規則", "FAQ"]


def ranks_for(index, bm25, qa, tag):
    texts = {c["id"]: c["text"] for c in index.chunks}

    def first(ids):
        return first_hit(qa["evidence"], [norm(texts[c]) for c in ids])

    out = {}
    q = qa["question"]
    out["hybrid"] = (q, first(hybrid_search(index, bm25, q, 10, tag)))
    for name, fn in [("rewrite", rewrite), ("rewrite2", rewrite2)]:
        s = fn(q)
        out[name] = (s, first(hybrid_search(index, bm25, s, 10, tag)))
    p = persona(qa)
    out["persona"] = (p, first(hybrid_search(index, bm25, p, 10, tag)))
    subs = decompose(q)
    ids = [c for c, _ in rrf(*[[(c, 0) for c in hybrid_search(index, bm25, s, 10, tag)] for s in subs], top=10)]
    out["decompose"] = (" / ".join(subs), first(ids))
    h = hyde(q)
    ids = [c for c, _ in rrf(index.search(h, k=10, tag=f"{tag}-ask"), bm25.search(q, k=10), top=10)]
    out["hyde"] = (h, first(ids))
    return out


def main():
    scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
    chunks = [c for d in docs_for(scale) for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag=f"l08-{scale}-build")
    bm25 = BM25Index(chunks)
    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                 if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
    fmt = lambda r: f"{r}位" if r else "圏外"
    if "--summary" not in sys.argv:
        by_id = {qa["qa_id"]: qa for qa in questions}
        for qid in [a for a in sys.argv[1:] if a.startswith("Q")]:
            qa = by_id[qid]
            print(f"## {qid}({qa['qtype']})")
            for name, (text, r) in ranks_for(index, bm25, qa, f"l08-{scale}").items():
                print(f"  [{name}] {fmt(r)}\n    {text}")
            print()
        return
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda qa: ranks_for(index, bm25, qa, f"l08-{scale}"), questions))
    in5 = lambda r: bool(r and r <= 5)
    print(f"# 規模{scale}: 質問{len(questions)}件。書き換えなし(hybrid)と比べて、上位5件に")
    for name in ["rewrite", "rewrite2", "persona", "decompose", "hyde"]:
        up = sum(1 for r in res if in5(r[name][1]) and not in5(r["hybrid"][1]))
        down = sum(1 for r in res if not in5(r[name][1]) and in5(r["hybrid"][1]))
        print(f"  {name}: 入った {up} / 外れた {down}")
    for name in ["rewrite", "rewrite2"]:
        added = Counter(k for qa, r in zip(questions, res) for k in KINDS if k in r[name][0] and k not in qa["question"])
        n = sum(1 for qa, r in zip(questions, res) if any(k in r[name][0] and k not in qa["question"] for k in KINDS))
        print(f"  {name}: 質問に無い資料の種類名が足された問 {n}(" + "、".join(f"{k} {v}" for k, v in added.most_common()) + ")")
    types = ["single", "multi_hop", "enumerate", "as_of"]
    print("\n# 型ごとの上位5件の当たり")
    print("| 方法 | " + " | ".join(f"{t}({sum(1 for qa in questions if qa['qtype'] == t)}問)" for t in types) + " |")
    for name in ["hybrid", "rewrite", "rewrite2", "persona", "decompose", "hyde"]:
        cells = []
        for t in types:
            rs = [r[name][1] for qa, r in zip(questions, res) if qa["qtype"] == t]
            cells.append(f"{sum(1 for x in rs if in5(x)) / len(rs):.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("  decompose の個数: " + "、".join(f"{k}個 {v}問" for k, v in sorted(Counter(len(r["decompose"][0].split(" / ")) for r in res).items())))


if __name__ == "__main__":
    main()

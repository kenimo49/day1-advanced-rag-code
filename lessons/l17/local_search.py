"""ローカル検索(講17): 質問に出てくる概念から1〜2段たどった関係を、ベクトル検索の結果に足して答える。

正解の関係表(data/graph/、講14で入れたもの=抜き出しが完全にできた場合のグラフ)を使い、
離れた2か所の質問(multi_hop)で、ベクトルのみ・hybrid・hybrid+ローカル検索を比べる。

`--show "質問"` で、その質問の種(起点にしたノード)・たどった関係・何段目かを表示する(API は使わない)。

使い方: python3 lessons/l17/local_search.py [--scale S|L] [--variant dirty|clean]
        python3 lessons/l17/local_search.py --show "旅費規程別表第2の海外の宿泊料は?"
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import graphrag, kg, llm  # noqa: E402
from course.answer import answer  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.graph import gold_as_graphrag_triples, load_graph  # noqa: E402
from course.loader import load_docs, load_questions  # noqa: E402
from course.score import score_answer  # noqa: E402
from course.search import BM25Index, Embedder, VectorIndex, rrf  # noqa: E402

LARGE = "text-embedding-3-large"


def docs_for(variant, scale):
    docs = load_docs(ROOT / "data" / "files" / variant)
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / f"{variant}_add")
    return docs


def run_one(qa, index, bm25, texts_by_id, g, alias, k=10):
    q = qa["question"]
    hyb_ids = [c for c, _ in rrf(index.search(q, k=k, tag="l17-ask"), bm25.search(q, k=k), top=5)]
    vec_ids = [c for c, _ in index.search(q, k=5, tag="l17-ask")]
    out = {}
    for name, ids in (("vector", vec_ids), ("hybrid", hyb_ids)):
        chunks = [index.by_id(c) for c in ids]
        res = answer(q, chunks, tag=f"l17-answer-{name}", asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
        out[name] = score_answer(qa, res["answer"])

    seeds, lines, edges = graphrag.local_search(q, g, alias=alias)
    chunks = [index.by_id(c) for c in hyb_ids]
    res = graphrag.answer_with_graph(q, lines, chunks, tag="l17-answer-graph",
                                     asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
    out["hybrid+graph"] = score_answer(qa, res["answer"])
    out["seeds"] = len(seeds)
    out["edges"] = len(edges)
    return out


def show(question, g, alias):
    seeds, lines, edges = graphrag.local_search(question, g, alias=alias)
    print(f"質問: {question}")
    print(f"種 {len(seeds)}個: {', '.join(seeds) if seeds else '(なし。質問の文字列にノードの名前・別名が出てこない)'}")
    for h in (1, 2):
        es = [e for e in edges if e[3] == h]
        if es:
            print(f"--- {h}段目 ({len(es)}本) ---")
            for u, r, v, _ in es:
                print(f"  {u} -[{r}]-> {v}")
    print(f"回答の段に渡す関係: {len(lines)}本(最大30本)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["S", "L"], default="L")
    ap.add_argument("--variant", default="dirty")
    ap.add_argument("--show", metavar="質問", help="この質問の種とたどった経路を表示して終わる")
    args = ap.parse_args()

    nodes, gold_edges, _ = load_graph()
    g = graphrag.build_graph(gold_as_graphrag_triples(nodes, gold_edges))
    alias = kg.alias_table(nodes)

    if args.show:
        show(args.show, g, alias)
        return

    docs = docs_for(args.variant, args.scale)
    chunks = [c for d in docs for c in struct(d, 800)]
    tag = f"l17-{args.variant}-{args.scale}"
    index = VectorIndex(chunks, Embedder(LARGE), tag=f"{tag}-build")
    bm25 = BM25Index(chunks)
    texts_by_id = {c["id"]: c["text"] for c in chunks}

    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test") if qa["qtype"] == "multi_hop"]
    mark = llm.cost_mark()
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(lambda qa: run_one(qa, index, bm25, texts_by_id, g, alias), questions))

    n = len(rows)
    for name in ("vector", "hybrid", "hybrid+graph"):
        correct = sum(r[name]["correct"] for r in rows) / n
        print(f"{name}: correct {correct:.3f} (n={n})")
    avg_seeds = sum(r["seeds"] for r in rows) / n
    avg_edges = sum(r["edges"] for r in rows) / n
    zero_seed = sum(1 for r in rows if r["seeds"] == 0) / n
    print(f"種の数の平均 {avg_seeds:.1f}  たどった辺の平均 {avg_edges:.1f}  種が1つも無かった質問 {zero_seed:.1%}")
    print(llm.cost_line(mark))


if __name__ == "__main__":
    main()

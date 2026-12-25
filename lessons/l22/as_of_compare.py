"""時点の質問(as_of 型)を、グラフ(Cypher で版をたどる)とベクトル(講09 の改善版)で比べる(講22)。

講21 の勝敗表は型ごと10問なので、時点の質問について「どちらが強いか」を言うには少ない。ここでは
評価セットの時点の質問を全部(48問)使い、同じ質問を2つの方法で答えさせる。

- ベクトル: 講09 の改善版(見出し800字・large・hybrid・書き換え)の上位5件で答える。`--rerank` で rerank も
  足す(講09 の report.py --rerank と同じ。数字を講09 にそろえるならこちら。rerank の点数が cache/ に無い組は
  sentence-transformers が要る)
- グラフ: 質問と基準日から Cypher を作って引き(講19 の text2cypher、基準日も見せる)、出てきたノードの
  出どころの本文と、講09 の改善版の上位3件を一緒に渡して答える

どちらも回答の段に質問者・基準日を渡す(講09 と同じ条件)。Neo4j に正解の関係表が入っていること
(`python3 lessons/l14/load.py --with-chunks`)が前提。

使い方: python3 lessons/l22/as_of_compare.py [--rerank] [--n 件数] [--show 5]
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lessons" / "l08"))
sys.path.insert(0, str(ROOT / "lessons" / "l19"))

from course import graphrag, llm  # noqa: E402
from course.answer import answer  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.loader import load_docs, load_questions  # noqa: E402
from course.score import score_answer  # noqa: E402
from course.search import BM25Index, Embedder, VectorIndex, rrf  # noqa: E402
from rewrite import rewrite2  # noqa: E402
from text2cypher import ids_from_rows, rows_as_lines, text2cypher  # noqa: E402

LARGE = "text-embedding-3-large"


def run_one(qa, driver, index, bm25, byid, reranker=None, texts=None):
    q = qa["question"]
    who = {"asker_profile": qa.get("asker_profile"), "as_of": qa.get("as_of")}
    rq = rewrite2(q)
    k = 20 if reranker else 10
    ids = [c for c, _ in rrf(index.search(rq, k=k, tag="l22-asof-ask"), bm25.search(rq, k=k), top=k)]
    if reranker:
        ids = [c for c, _ in reranker.rerank(q, [(c, 0) for c in ids], texts, top=5)]
    else:
        ids = ids[:5]
    res_v = answer(q, [byid[i] for i in ids], tag="l22-asof-answer-vector", **who)

    cy, status, rows = text2cypher(q, driver, tag="l22-asof-t2c", as_of=qa.get("as_of"))
    gids = ids_from_rows(rows, set(byid))
    gids_used = (gids[:8] + [i for i in ids[:3] if i not in gids]) if gids else ids
    res_g = graphrag.answer_with_graph(q, rows_as_lines(rows), [byid[i] for i in gids_used],
                                       tag="l22-asof-answer-graph", **who)
    sv, sg = score_answer(qa, res_v["answer"]), score_answer(qa, res_g["answer"])
    return {"qa_id": qa["qa_id"], "question": q, "as_of": qa.get("as_of"), "dirt": qa.get("dirt") or [],
            "vector": sv, "graph": sg, "status": status, "graph_chunks": len(gids), "cypher": cy}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--show", type=int, default=5, help="勝ち負けが分かれた問を何問ずつ表示するか")
    ap.add_argument("--rerank", action="store_true", help="ベクトルの側に rerank も足す(講09 の改善後の数字にそろう)")
    args = ap.parse_args()
    reranker = None
    if args.rerank:
        from course.search import Reranker
        reranker = Reranker()

    uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    docs = load_docs(ROOT / "data" / "files" / "dirty")
    chunks = [c for d in docs for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag="l22-asof-build")
    bm25 = BM25Index(chunks)
    byid = {c["id"]: c for c in chunks}
    texts = {c["id"]: c["text"] for c in chunks}

    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test") if qa["qtype"] == "as_of"]
    if args.n:
        questions = questions[: args.n]

    mark = llm.cost_mark()
    with ThreadPoolExecutor(1 if reranker else 6) as ex:
        rows = list(ex.map(lambda qa: run_one(qa, driver, index, bm25, byid, reranker, texts), questions))
    driver.close()
    if reranker and reranker.scored:
        reranker.save()

    n = len(rows)
    print(f"時点の質問 {n}問(規模S・汚れあり版)")
    vlabel = "ベクトル(講09 の改善版、rerank あり)" if reranker else "ベクトル(講09 の改善版、rerank なし)"
    for name, label in (("vector", vlabel), ("graph", "グラフ(Cypher で版をたどる+本文)")):
        ok = sum(r[name]["correct"] for r in rows)
        stale = sum(r[name]["stale"] for r in rows)
        print(f"  {label}: 正解 {ok}/{n} ({ok / n:.1%})  古い版の値で答えた {stale}問")
    print(f"  Cypher の状態: {dict(Counter(r['status'] for r in rows))}  本文が取れた問 {sum(1 for r in rows if r['graph_chunks'])}/{n}")

    cats = Counter()
    for r in rows:
        v, g = r["vector"]["correct"], r["graph"]["correct"]
        cats["両方正解" if v and g else "ベクトルのみ正解" if v else "グラフのみ正解" if g else "両方不正解"] += 1
    print(f"  1問ずつ: {dict(cats)}")

    for want, label in (((False, True), "グラフのみ正解"), ((True, False), "ベクトルのみ正解")):
        hit = [r for r in rows if (r["vector"]["correct"], r["graph"]["correct"]) == want]
        if hit:
            print(f"\n--- {label}の問(先頭{min(args.show, len(hit))}問) ---")
            for r in hit[: args.show]:
                print(f"  {r['qa_id']} (基準日 {r['as_of']}) {r['question'][:50]}")
                print(f"    Cypher[{r['status']}]: {' '.join(r['cypher'].split())[:140]}")
    print("\n" + llm.cost_line(mark))


if __name__ == "__main__":
    main()

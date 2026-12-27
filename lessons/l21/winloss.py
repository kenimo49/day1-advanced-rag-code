"""GraphRAG(ルール振り分け、講20のrouter.py)とベクトル検索(hybridのみ)を使い分けた結果を、
型・汚れごとの勝敗表にする。同じ質問を2回答え直させて、1問ごとの勝ち負けが回で入れ替わることも見せる
(講09で測った数十問の型は、十数ポイントの差が無いと「勝った」と言えない)。

使い方: python3 lessons/l21/winloss.py [--n-per-type 10]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import llm  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.loader import load_docs  # noqa: E402
from course.score import score_answer  # noqa: E402
from course.search import BM25Index, Embedder, VectorIndex  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "l20"))
from methods import use  # noqa: E402
from router import QTYPES, route, sample  # noqa: E402

LARGE = "text-embedding-3-large"


def run_round(questions, driver, index, bm25, byid, seed_key):
    def one(qa):
        res_a, _ = use("hybrid", qa, driver, index, bm25, byid, seed_key=seed_key)
        res_b, _ = use(route(qa["qtype"]), qa, driver, index, bm25, byid, seed_key=seed_key)
        a_ok = score_answer(qa, res_a["answer"])["correct"]
        b_ok = score_answer(qa, res_b["answer"])["correct"]
        return {"qa_id": qa["qa_id"], "qtype": qa["qtype"], "dirt": qa.get("dirt"), "a": a_ok, "b": b_ok}

    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, questions))


def classify(row):
    if row["a"] and row["b"]:
        return "両方正解"
    if row["a"] and not row["b"]:
        return "hybridだけが正解"
    if row["b"] and not row["a"]:
        return "グラフ併用だけが正解"
    return "両方不正解"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-type", type=int, default=10)
    args = ap.parse_args()

    uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    docs = load_docs(ROOT / "data" / "files" / "dirty")
    chunks = [c for d in docs for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag="l21-build")
    bm25 = BM25Index(chunks)
    byid = {c["id"]: c for c in chunks}

    questions = sample(args.n_per_type)
    mark = llm.cost_mark()
    run1 = run_round(questions, driver, index, bm25, byid, seed_key="")
    run2 = run_round(questions, driver, index, bm25, byid, seed_key="run2")
    driver.close()

    print("--- 1回目 ---")
    for t in QTYPES:
        rs = [r for r in run1 if r["qtype"] == t]
        cats = {}
        for r in rs:
            c = classify(r)
            cats[c] = cats.get(c, 0) + 1
        print(f"  {t}: {cats}")

    print("\n--- 1回目・汚れごと(1問に汚れが複数あれば、それぞれに数える。汚れなしは「なし」) ---")
    dirts = sorted({d for r in run1 for d in (r["dirt"] or ["なし"])})
    for d in dirts:
        rs = [r for r in run1 if d in (r["dirt"] or ["なし"])]
        cats = {}
        for r in rs:
            c = classify(r)
            cats[c] = cats.get(c, 0) + 1
        print(f"  {d} ({len(rs)}問): {cats}")

    by_id1 = {r["qa_id"]: classify(r) for r in run1}
    by_id2 = {r["qa_id"]: classify(r) for r in run2}
    flipped = [qid for qid in by_id1 if by_id1[qid] != by_id2[qid]]
    print(f"\n2回目で勝ち負けの分類が変わった質問: {len(flipped)}/{len(by_id1)}")
    for qid in flipped[:10]:
        print(f"  {qid}: {by_id1[qid]} → {by_id2[qid]}")
    print("\n" + llm.cost_line(mark))


if __name__ == "__main__":
    main()
